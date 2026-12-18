#include "internal.h"
#include "internal/sanitizers.h"
#include "internal/string.h"
#include "internal/hash.h"
#include "internal/array.h"
#include "internal/variable.h"
#include "internal/compile.h"
#include "internal/class.h"
#include "internal/fixnum.h"
#include "internal/numeric.h"
#include "internal/gc.h"
#include "internal/vm.h"
#include "yjit.h"
#include "vm_core.h"
#include "vm_callinfo.h"
#include "builtin.h"
#include "insns.inc"
#include "insns_info.inc"
#include "zjit.h"
#include "vm_insnhelper.h"
#include "probes.h"
#include "probes_helper.h"
#include "constant.h"
#include "iseq.h"
#include "ruby/debug.h"
#include "internal/cont.h"
#include "internal/jit.h"
#include "ractor_core.h"
#include "shape.h"
#include "eval_intern.h"
#include "internal/object.h"

#ifndef _WIN32
#include <sys/mman.h>
#endif

// This build config impacts the pointer tagging scheme and we only want to
// support one scheme for simplicity.
STATIC_ASSERT(pointer_tagging_scheme, USE_FLONUM);
STATIC_ASSERT(rarray_embed_capa_in_flags,
    !RBASIC_SHAPE_ID_FIELD &&
    offsetof(struct RArray, as.ary) == sizeof(struct RBasic));

// ZJIT's hand-written control frame size doesn't include bp_check, so ZJIT would get the size of
// a control frame wrong in a build that has it.
#if VM_DEBUG_BP_CHECK
#error "ZJIT does not support VM_DEBUG_BP_CHECK"
#endif

enum zjit_struct_offsets {
    RUBY_OFFSET_THREAD_RACTOR = offsetof(rb_thread_t, ractor),
    RUBY_OFFSET_RARRAY_AS_HEAP_AUX_CAPA = offsetof(struct RArray, as.heap.aux.capa),
    RUBY_RARRAY_SHARED_ROOT_FLAG = RARRAY_SHARED_ROOT_FLAG,
    RUBY_RARRAY_EMBED_CAPA_SHIFT = SHAPE_FLAG_SHIFT + SHAPE_ID_CAPACITY_OFFSET,
    RUBY_RARRAY_EMBED_CAPA_MASK = SHAPE_ID_CAPACITY_MAX,
};

enum zjit_string_flags {
    RSTRING_DEPENDANT_MASK = STR_DEPENDANT_MASK,
};

// Struct offsets that cannot be constants in the checked-in bindgen output
// (zjit/src/cruby_bindings.inc.rs) because they vary with the build target
// and configuration. For example, offsetof(rb_ractor_t, newobj_cache) depends
// on the sizes of pthread types embedded in rb_ractor_t, which differ across
// architectures and OSes, as well as on VM_CHECK_MODE and RACTOR_CHECK_MODE.
// This table is filled out at C compile time and read by Rust at JIT compile
// time. Offsets that are identical on all supported builds should be added to
// enum zjit_struct_offsets above instead.
struct rb_zjit_runtime_offsets {
    int32_t ractor_newobj_cache;
    int32_t ractor_objspace;
    int32_t ec_zjit_unwind_cfp;
    int32_t ec_zjit_unwind_val;
    int32_t ec_zjit_unwind_frames;
    int32_t rclass_superclass_depth;
    int32_t rclass_superclasses;
};
const struct rb_zjit_runtime_offsets rb_zjit_runtime_offsets = {
    .ractor_newobj_cache = offsetof(rb_ractor_t, newobj_cache),
    .ractor_objspace = offsetof(rb_ractor_t, objspace),
    .ec_zjit_unwind_cfp = offsetof(rb_execution_context_t, zjit_unwind_cfp),
    .ec_zjit_unwind_val = offsetof(rb_execution_context_t, zjit_unwind_val),
    .ec_zjit_unwind_frames = offsetof(rb_execution_context_t, zjit_unwind_frames),
    .rclass_superclass_depth = offsetof(struct RClass_and_rb_classext_t, classext.superclass_depth),
    .rclass_superclasses = offsetof(struct RClass_and_rb_classext_t, classext.superclasses),
};

// Special JITFrame used by all C method calls. We don't control the native
// stack layout for C frames, so cfp->jit_return points at this static frame
// via the ZJIT_JIT_RETURN_C_FRAME sentinel instead of a per-call allocation.
const zjit_jit_frame_t rb_zjit_c_frame = (zjit_jit_frame_t) {
    .pc = 0,
    .iseq = 0,
    .stack_map = NULL,
};

#if !defined(_WIN32) && defined(MAP_ANONYMOUS)
uint8_t *rb_jit_align_ptr(uint8_t *ptr, uint32_t multiple); // defined in jit.c

// Reserve address space that lives entirely below INT32_MAX for JITFrame.
//
// When a JITFrame pointer fits in 32 bits, x86_64 can encode the store
// as `mov qword ptr [mem], imm32` (8 bytes) instead of `movabs` + a store,
// and arm64 materializes it in two instructions instead of four.
//
// Like rb_jit_reserve_addr_space in jit.c, this only reserves address space (PROT_NONE).
// VirtualMem is in charge of mapping physical memory into the reserved space page by page.
void *
rb_zjit_reserve_low_addr_space(size_t size)
{
    void *mem_block = MAP_FAILED;

    // Linux (x86_64): Use MAP_32BIT to map within the first 2GiB of address space.
    // This works only for x86_64, and the kernel restricts it to [1GiB, 2GiB).
  #ifdef MAP_32BIT
    mem_block = mmap(NULL, size, PROT_NONE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
  #endif

    // Linux (all arch): Probe a free hole below 2GiB if MAP_32BIT is not possible.
    // MAP_FIXED_NOREPLACE fails rather than clobbering an existing mapping.
  #if defined(MAP_FIXED_NOREPLACE) && defined(_SC_PAGESIZE)
    if (mem_block == MAP_FAILED) {
        // Distance between probes. 64MiB sweeps the usable 2GiB in at most 32 mmap calls.
        const uintptr_t probe_stride = 64 * 1024 * 1024;
        const uint32_t page_size = (uint32_t)sysconf(_SC_PAGESIZE);
        const uintptr_t limit = (uintptr_t)INT32_MAX - size;
        for (uintptr_t addr = probe_stride; addr < limit; addr += probe_stride) {
            // mmap only honors a hint that is page-aligned.
            void *req = rb_jit_align_ptr((uint8_t *)addr, page_size);
            mem_block = mmap(req, size, PROT_NONE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
            if (mem_block != MAP_FAILED) break;
        }
    }
  #endif

    if (mem_block == MAP_FAILED) return NULL;

    // Both MAP_32BIT and MAP_FIXED_NOREPLACE are advisory in some platforms, e.g.
    // sandboxes or older kernels. Fallback to normal allocation if it doesn't work.
    if ((uintptr_t)mem_block + size > (uintptr_t)INT32_MAX) {
        munmap(mem_block, size);
        return NULL;
    }
    ruby_annotate_mmap(mem_block, size, "Ruby:rb_zjit_reserve_low_addr_space");
    return mem_block;
}

#else

// Windows not supported for now
void *rb_zjit_reserve_low_addr_space(size_t size) { return NULL; }

#endif

static VALUE
rb_zjit_total_compile_time_ns_get(rb_execution_context_t *ec, VALUE self)
{
    return ULL2NUM(rb_zjit_total_compile_time_ns);
}

static VALUE
rb_zjit_max_compile_time_ns_get(rb_execution_context_t *ec, VALUE self)
{
    return ULL2NUM(rb_zjit_max_compile_time_ns);
}

void rb_zjit_update_max_compile_time_ns(uint64_t max_compile_time_ns);

static VALUE
rb_zjit_max_compile_time_ns_set(rb_execution_context_t *ec, VALUE self, VALUE max_compile_time_ns)
{
    rb_zjit_update_max_compile_time_ns(NUM2ULL(max_compile_time_ns));
    return max_compile_time_ns;
}

void rb_zjit_profile_disable(const rb_iseq_t *iseq);
int rb_zjit_insn_to_bare_insn(int insn);

void
rb_zjit_compile_iseq(const rb_iseq_t *iseq, rb_execution_context_t *ec, bool jit_exception)
{
    RB_VM_LOCKING() {
        rb_vm_barrier();

        // Compile a block version starting at the current instruction
        uint8_t *rb_zjit_iseq_gen_entry_point(const rb_iseq_t *iseq, rb_execution_context_t *ec, bool jit_exception); // defined in Rust
        uintptr_t code_ptr = (uintptr_t)rb_zjit_iseq_gen_entry_point(iseq, ec, jit_exception);

        if (jit_exception) {
            rb_iseq_jit_data_must(iseq)->jit_exception = (rb_jit_func_t)code_ptr;
        }
        else {
            ISEQ_BODY(iseq)->jit_entry = (rb_jit_func_t)code_ptr;
        }
    }
}

// This is used by a function stub to install compiled code as the ISEQ's entry point.
void
rb_zjit_iseq_set_jit_entry(const rb_iseq_t *iseq, void *code_ptr)
{
    ISEQ_BODY(iseq)->jit_entry = (rb_jit_func_t)code_ptr;
}

extern VALUE *rb_vm_base_ptr(struct rb_control_frame_struct *cfp);

// Convert a given ISEQ's instructions to zjit_* instructions
void
rb_zjit_profile_enable(const rb_iseq_t *iseq)
{
    // This table encodes an opcode into the instruction's address
    const void *const *insn_table = rb_vm_get_insns_address_table();

    unsigned int insn_idx = 0;
    while (insn_idx < iseq_body_iseq_size(ISEQ_BODY(iseq))) {
        int insn = rb_vm_insn_addr2opcode((void *)ISEQ_BODY(iseq)->iseq_encoded[insn_idx]);
        int zjit_insn = vm_bare_insn_to_zjit_insn(insn);
        if (insn != zjit_insn) {
            ISEQ_BODY(iseq)->iseq_encoded[insn_idx] = vm_insn_repack_insn(ISEQ_BODY(iseq)->iseq_encoded[insn_idx], (VALUE)insn_table[zjit_insn]);
        }
        insn_idx += insn_len(insn);
    }
}

// Return false if a function stub has not collected enough profiles yet, enabling
// profiling instructions as needed. Return true once enough profiles are collected.
bool
rb_zjit_iseq_has_profiled_enough(const rb_iseq_t *iseq)
{
    struct rb_iseq_jit_data *jit_data = rb_iseq_jit_data_must(iseq);

    if (jit_data->entry_calls < rb_zjit_profile_threshold) {
        // Skip the unprofiled warmup. The compiled caller already establishes
        // that the callee is hot, so go straight to the profiling window.
        jit_data->entry_calls = rb_zjit_profile_threshold;
        rb_zjit_profile_enable(iseq);
    }
    else {
        jit_data->entry_calls++;
    }

    return jit_data->entry_calls >= rb_zjit_call_threshold;
}

void rb_zjit_iseq_mark_hot_loop(const rb_iseq_t *iseq);

// Number of backward branches taken by the interpreter. See JIT_BACKEDGE().
unsigned int rb_zjit_backedge_count = 0;

// Count a sampled backward branch like a call so rarely-called looping ISEQs compile.
void
rb_zjit_iseq_backedge(const rb_iseq_t *iseq)
{
    if (ISEQ_BODY(iseq)->jit_entry != NULL) {
        return;
    }
    struct rb_iseq_jit_data *jit_data = rb_iseq_jit_data_ensure(iseq);
    if (jit_data->entry_calls + 1 >= rb_zjit_call_threshold) {
        return;
    }
    jit_data->entry_calls++;
    if (jit_data->entry_calls == rb_zjit_profile_threshold) {
        rb_zjit_profile_enable(iseq);
        rb_zjit_iseq_mark_hot_loop(iseq);
    }
}

// Convert a given ISEQ's ZJIT instructions to bare instructions
void
rb_zjit_profile_disable(const rb_iseq_t *iseq)
{
    // This table encodes an opcode into the instruction's address
    const void *const *insn_table = rb_vm_get_insns_address_table();

    unsigned int insn_idx = 0;
    while (insn_idx < iseq_body_iseq_size(ISEQ_BODY(iseq))) {
        int insn = rb_vm_insn_addr2opcode((void *)ISEQ_BODY(iseq)->iseq_encoded[insn_idx]);
        int bare_insn = vm_zjit_insn_to_bare_insn(insn);
        if (insn != bare_insn) {
            ISEQ_BODY(iseq)->iseq_encoded[insn_idx] = vm_insn_repack_insn(ISEQ_BODY(iseq)->iseq_encoded[insn_idx], (VALUE)insn_table[bare_insn]);
        }
        insn_idx += insn_len(insn);
    }
}

// Map `zjit_* instructions back to their bare form. This is an identity function for all others.
int
rb_zjit_insn_to_bare_insn(int insn)
{
    return vm_zjit_insn_to_bare_insn(insn);
}

// Update a YARV instruction to a given opcode (to disable ZJIT profiling).
void
rb_zjit_iseq_insn_set(const rb_iseq_t *iseq, unsigned int insn_idx, enum ruby_vminsn_type bare_insn)
{
#if RUBY_DEBUG
    int insn = rb_vm_insn_addr2opcode((void *)ISEQ_BODY(iseq)->iseq_encoded[insn_idx]);
    RUBY_ASSERT(vm_zjit_insn_to_bare_insn(insn) == (int)bare_insn);
#endif
    const void *const *insn_table = rb_vm_get_insns_address_table();
    ISEQ_BODY(iseq)->iseq_encoded[insn_idx] = vm_insn_repack_insn(ISEQ_BODY(iseq)->iseq_encoded[insn_idx], (VALUE)insn_table[bare_insn]);
}

void
rb_zjit_print_exception(void)
{
    VALUE exception = rb_errinfo();
    rb_set_errinfo(Qnil);
    assert(RTEST(exception));
    rb_warn("Ruby error: %"PRIsVALUE"", rb_funcall(exception, rb_intern("full_message"), 0));
}

bool
rb_zjit_singleton_class_p(VALUE klass)
{
    return RCLASS_SINGLETON_P(klass);
}

bool
rb_zjit_iclass_for_refinement_p(VALUE iclass)
{
    return RICLASS_FOR_REFINEMENT_P(iclass);
}

// Return the cached CME for `mid_sym` on `recv`'s class, or NULL if absent or invalidated.
// Never fills the cache, allocates, or takes the VM lock.
const rb_callable_method_entry_t *
rb_zjit_cached_cme(VALUE recv, VALUE mid_sym)
{
    const rb_callable_method_entry_t *cme =
        rb_cached_callable_method_entry(CLASS_OF(recv), rb_sym2id(mid_sym));
    return cme && !UNDEFINED_METHOD_ENTRY_P(cme) ? cme : NULL;
}

/* Sets all of the required shape flags for the object including the layout type,
 * the frozen status, and the slot size. Mimics `rb_newobj`.
 */
VALUE
rb_zjit_new_obj_shape(VALUE flags, size_t alloc_size)
{
    shape_id_t shape_id;
    switch (flags & T_MASK) {
      case T_OBJECT:
        shape_id = ROOT_SHAPE_ID;
        break;
      case T_STRUCT:
        shape_id = ROOT_SHAPE_ID | SHAPE_ID_LAYOUT_EXTENDED;
        break;
      case T_DATA:
        shape_id = ROOT_SHAPE_ID | SHAPE_ID_LAYOUT_RDATA;
        break;
      default:
        shape_id = ROOT_SHAPE_ID | SHAPE_ID_LAYOUT_OTHER;
        break;
    }

    if (flags & FL_FREEZE) {
        shape_id = rb_shape_transition_frozen(shape_id);
    }

    shape_id = rb_shape_transition_slot_size(shape_id, rb_gc_size_slot_size(alloc_size));

    return (flags & SHAPE_FLAG_MASK) | ((VALUE)shape_id << SHAPE_FLAG_SHIFT);
}

// Direct-mapped (shape, name) cache of ivar indexes for unspecialized T_OBJECT/class reads.
// Shapes are never freed and an ivar's index on a shape never changes; used only single-Ractor.
#define ZJIT_IVAR_CACHE_BITS 12
struct zjit_ivar_cache_entry {
    ID id;
    shape_id_t shape_id;
    attr_index_t index;
};
static struct zjit_ivar_cache_entry zjit_ivar_cache[1 << ZJIT_IVAR_CACHE_BITS];

static inline bool
zjit_obj_ivar_index(VALUE obj, ID id, VALUE *fields_obj, attr_index_t *index)
{
    if (SPECIAL_CONST_P(obj) || rb_multi_ractor_p()) {
        return false;
    }
    switch (BUILTIN_TYPE(obj)) {
      case T_OBJECT:
        *fields_obj = ROBJECT_FIELDS_OBJ(obj);
        break;
      case T_CLASS:
      case T_MODULE:
        if (!rb_class_owned_p(obj) || !RCLASS_PRIME_CLASSEXT_WRITABLE_P(obj) || !(*fields_obj = RCLASS_PRIME_FIELDS_OBJ(obj))) {
            return false;
        }
        break;
      default:
        return false;
    }
    shape_id_t shape_id = RBASIC_SHAPE_ID(*fields_obj);
    if (rb_shape_complex_p(shape_id)) {
        return false;
    }

    shape_id_t read_shape_id = shape_id & SHAPE_ID_READ_ONLY_MASK;
    uint32_t hash = (read_shape_id ^ (uint32_t)(id >> 4)) * 2654435761u;
    struct zjit_ivar_cache_entry *entry = &zjit_ivar_cache[hash >> (32 - ZJIT_IVAR_CACHE_BITS)];
    if (entry->id != id || entry->shape_id != read_shape_id) {
        attr_index_t new_index;
        if (!rb_shape_get_iv_index(shape_id, id, &new_index)) {
            new_index = ATTR_INDEX_NOT_SET;
        }
        *entry = (struct zjit_ivar_cache_entry){ .id = id, .shape_id = read_shape_id, .index = new_index };
    }
    *index = entry->index;
    return true;
}

VALUE rb_vm_getinstancevariable(const rb_iseq_t *iseq, VALUE obj, ID id, IVC ic);

VALUE
rb_zjit_getinstancevariable(const rb_iseq_t *iseq, VALUE obj, ID id, IVC ic)
{
    VALUE fields_obj;
    attr_index_t index;
    if (zjit_obj_ivar_index(obj, id, &fields_obj, &index)) {
        return index == ATTR_INDEX_NOT_SET ? Qnil : rb_imemo_fields_ptr(fields_obj)[index];
    }
    return rb_vm_getinstancevariable(iseq, obj, id, ic);
}

VALUE
rb_zjit_defined_ivar(VALUE obj, ID id, VALUE pushval)
{
    VALUE fields_obj;
    attr_index_t index;
    if (zjit_obj_ivar_index(obj, id, &fields_obj, &index)) {
        return index == ATTR_INDEX_NOT_SET ? Qnil : pushval;
    }
    VALUE result = rb_ivar_defined(obj, id);
    return result ? pushval : Qnil;
}

bool
rb_zjit_method_tracing_currently_enabled(void)
{
    rb_event_flag_t tracing_events;
    if (rb_multi_ractor_p()) {
        tracing_events = ruby_vm_event_enabled_global_flags;
    }
    else {
        // At the time of writing, events are never removed from
        // ruby_vm_event_enabled_global_flags so always checking using it would
        // mean we don't compile even after tracing is disabled.
        tracing_events = rb_ec_ractor_hooks(GET_EC())->events;
    }

    return tracing_events & (RUBY_EVENT_C_CALL | RUBY_EVENT_C_RETURN);
}

// Check if any ISEQ trace events are currently enabled.
// Used to prevent ZJIT from compiling while tracing is active, since ZJIT's
// send fallback (rb_vm_opt_send_without_block) uses VM_EXEC which sets
// VM_FRAME_FLAG_FINISH on the callee frame, changing exception handling
// semantics for throw TAG_RETURN (e.g. return from rescue).
bool
rb_zjit_iseq_tracing_currently_enabled(void)
{
    rb_event_flag_t tracing_events;
    if (rb_multi_ractor_p()) {
        tracing_events = ruby_vm_event_enabled_global_flags;
    }
    else {
        tracing_events = rb_ec_ractor_hooks(GET_EC())->events;
    }

    return tracing_events & ISEQ_TRACE_EVENTS;
}

bool
rb_zjit_insn_leaf(int insn, const VALUE *opes)
{
    return insn_leaf(insn, opes);
}

struct rb_iseq_parameters
rb_zjit_iseq_params(const rb_iseq_t *iseq)
{
    struct rb_iseq_parameters params;
    rb_iseq_param_get(ISEQ_BODY(iseq), &params);
    return params;
}

ID
rb_zjit_local_id(const rb_iseq_t *iseq, unsigned idx)
{
    return ISEQ_BODY(iseq)->local_table[idx];
}

// Return true if unwinding a `break` or non-local `return` through a frame of `iseq`
// stopped at `epc` (the PC offset after the current instruction) would run an ensure
// clause, like vm_exec_handle_exception() does.
bool
rb_zjit_iseq_ensure_covers_p(const rb_iseq_t *iseq, unsigned int epc)
{
    const struct iseq_catch_table *ct = ISEQ_BODY(iseq)->catch_table;
    if (!ct) return false;
    for (unsigned int i = 0; i < ct->size; i++) {
        const struct iseq_catch_table_entry *entry = UNALIGNED_MEMBER_PTR(ct, entries[i]);
        if (entry->type == CATCH_TYPE_ENSURE && entry->start < epc && entry->end >= epc) {
            return true;
        }
    }
    return false;
}

// Return true if leaving a frame of `iseq` may have to fire a return or b_return event: a TracePoint
// for one of them has been enabled since the ISEQ was made, or one is targeted at the ISEQ. The
// interpreter fires them at `leave`, and for a `throw` when it unwinds the frame.
bool
rb_zjit_iseq_return_traced_p(const rb_iseq_t *iseq)
{
    return iseq->aux.exec.local_hooks_cnt > 0 ||
        (iseq->aux.exec.global_trace_events & (RUBY_EVENT_RETURN | RUBY_EVENT_B_RETURN)) != 0;
}

// Return true if a `break` from `block_iseq` lands at `epc`, the PC after its call in `iseq`.
// This mirrors the catch table lookup that vm_throw_start() does for `break`.
bool
rb_zjit_iseq_break_lands_p(const rb_iseq_t *iseq, const rb_iseq_t *block_iseq, unsigned int epc)
{
    const struct iseq_catch_table *ct = ISEQ_BODY(iseq)->catch_table;
    if (!ct) return false;
    for (unsigned int i = 0; i < ct->size; i++) {
        const struct iseq_catch_table_entry *entry = UNALIGNED_MEMBER_PTR(ct, entries[i]);
        if (entry->type == CATCH_TYPE_BREAK && entry->iseq == block_iseq &&
            entry->start < epc && entry->end >= epc) {
            return entry->cont == epc;
        }
    }
    return false;
}

bool rb_zjit_cme_is_cfunc(const rb_callable_method_entry_t *me, const void *func);

const struct rb_callable_method_entry_struct *
rb_zjit_vm_search_method(VALUE cd_owner, struct rb_call_data *cd, VALUE recv);

rb_alloc_func_t rb_zjit_class_get_alloc_func(VALUE klass);

// Defined in struct.c, where struct_alloc and the members ivar are visible.
bool rb_zjit_class_has_struct_allocator(VALUE klass);
rb_len_t rb_zjit_struct_num_members(VALUE klass);
ID rb_zjit_struct_member_id(VALUE klass, rb_len_t index);
bool rb_zjit_struct_embedded_p(rb_len_t num_members);
VALUE rb_struct_s_keyword_init(VALUE klass);

VALUE rb_class_allocate_instance(VALUE klass);

bool
rb_zjit_class_has_default_allocator(VALUE klass)
{
    assert(RCLASS_INITIALIZED_P(klass));
    assert(!RCLASS_SINGLETON_P(klass));
    rb_alloc_func_t alloc = rb_zjit_class_get_alloc_func(klass);
    return alloc == rb_class_allocate_instance;
}

bool
rb_zjit_callable_method_entry_is_undefined(const rb_callable_method_entry_t *cme)
{
    return UNDEFINED_METHOD_ENTRY_P(cme);
}

VALUE rb_vm_get_untagged_block_handler(rb_control_frame_t *reg_cfp);
bool rb_vm_once_done_value(VALUE once_storage, VALUE *result);

bool
rb_zjit_array_aref_with_adjusted_index(VALUE ary, rb_len_t index, VALUE *out)
{
    RUBY_ASSERT(RB_TYPE_P(ary, T_ARRAY));
    if (index >= 0 && index < RARRAY_LEN(ary)) {
        *out = RARRAY_AREF(ary, index);
        return true;
    }
    else {
        return false;
    }
}

rb_cref_t *rb_vm_get_cref(const VALUE *ep);

// Return true if ZJIT records the lexical scope `cref`: it's shareable, and no scope in it is pushed
// by eval, dynamic, or a singleton class
static bool
zjit_cref_recordable_p(const rb_cref_t *cref)
{
    // Another Ractor's local GC can free an unshareable cref without calling ZJIT's weak-reference
    // handler, but a local mark with more than one objspace keeps shareable crefs alive. Method
    // definitions make their crefs shareable (rb_vm_cref_make_shareable()), so few are rejected.
    if (cref && !RB_OBJ_SHAREABLE_P((VALUE)cref)) return false;

    for (const rb_cref_t *c = cref; c; c = CREF_NEXT(c)) {
        // rb_zjit_cref_may_search_class_p() can't use a cref pushed by eval, and constants aren't
        // folded under a dynamic cref. The class of a singleton cref (instance_eval with a string)
        // is the receiver's singleton class, so its code only runs for that receiver.
        if (CREF_PUSHED_BY_EVAL(c) || CREF_DYNAMIC(c) || CREF_SINGLETON(c)) return false;
    }
    return true;
}

// Return the lexical scope (cref) of an ISEQ frame, or NULL if ZJIT doesn't record it
const rb_cref_t *
rb_zjit_frame_cref(const rb_control_frame_t *cfp)
{
    const rb_cref_t *cref = rb_vm_get_cref(cfp->ep);
    return zjit_cref_recordable_p(cref) ? cref : NULL;
}

// Return the lexical scope (cref) of the frames of an ISEQ method, or NULL if ZJIT doesn't record
// it or `cme` is another type of method
const rb_cref_t *
rb_zjit_cme_cref(const rb_callable_method_entry_t *cme)
{
    if (cme->def->type != VM_METHOD_TYPE_ISEQ) return NULL;
    const rb_cref_t *cref = cme->def->body.iseq.cref;
    return zjit_cref_recordable_p(cref) ? cref : NULL;
}

// Called when defineclass or a method definition binds an ISEQ to a cref. If that happens twice,
// e.g. `module M` runs again after remove_const(:M), the ISEQ has no single lexical scope anymore.
// A cref that ZJIT doesn't record counts too: under an eval cref, e.g. a `def` in a class_eval
// block, constants are looked up in the scopes below it.
void
rb_zjit_iseq_cref_bound(const rb_iseq_t *iseq)
{
    // Two Ractors may bind the same ISEQ at once, and both must not see it unbound
    RB_VM_LOCKING() {
        if (!FL_TEST_RAW((VALUE)iseq, ISEQ_CREF_BOUND)) {
            FL_SET_RAW((VALUE)iseq, ISEQ_CREF_BOUND);
        }
        else if (!FL_TEST_RAW((VALUE)iseq, ISEQ_CREF_REBOUND)) {
            FL_SET_RAW((VALUE)iseq, ISEQ_CREF_REBOUND);
            rb_zjit_iseq_cref_rebound(iseq);
        }
    }
}

// Return true if the cref of the ISEQ's frames comes from an ISEQ that was bound to a cref again.
// A block gets its cref from the method or the class body that it's in.
bool
rb_zjit_iseq_cref_rebound_p(const rb_iseq_t *iseq)
{
    const rb_iseq_t *local_iseq = ISEQ_LOCAL(iseq);
    return FL_TEST_RAW((VALUE)(local_iseq ? local_iseq : iseq), ISEQ_CREF_REBOUND);
}

// Return true if a constant lookup in the lexical scope `cref` may search `klass`. It checks the
// scopes and the ancestors that vm_get_ev_const() searches for a constant without a scope (`Foo`).
// `cref` is one that zjit_cref_recordable_p() accepts, so no scope in it is pushed by eval.
bool
rb_zjit_cref_may_search_class_p(const rb_cref_t *cref, VALUE klass)
{
    // Ancestors are per box, and the code may run in another box than the current one
    if (rb_box_available()) return true;

    for (const rb_cref_t *c = cref; c; c = CREF_NEXT(c)) {
        if (CREF_CLASS(c) == klass) return true;
    }
    VALUE cref_class = CREF_CLASS(cref);
    if (!RB_TYPE_P(cref_class, T_CLASS) && !RB_TYPE_P(cref_class, T_MODULE)) return true;
    if (rb_class_search_ancestor(cref_class, klass)) return true;
    // A module falls back to Object (rb_const_search())
    return RB_TYPE_P(cref_class, T_MODULE) && rb_class_search_ancestor(rb_cObject, klass);
}

void rb_zjit_handle_weak_references(void *objspace); // in Rust

static void
zjit_weak_references_handle(void *ptr, void *objspace)
{
    // If there are multiple Ractors, shareable weakref handling need to be skipped until global GC.
    if (!rb_gc_during_global_gc_p() && !rb_gc_single_objspace_p()) return;

    rb_zjit_handle_weak_references(objspace);
}

static const rb_data_type_t zjit_weak_references_type = {
    "ZJIT/weak_references",
    {NULL, NULL, NULL, NULL, zjit_weak_references_handle},
    0, 0, RUBY_TYPED_FREE_IMMEDIATELY | RUBY_TYPED_WB_PROTECTED
};

// Make the object that declares ZJIT's weak references to the GC. After marking, the GC calls
// rb_zjit_handle_weak_references() for it, which drops the references to dead objects.
VALUE
rb_zjit_weak_references_new(void)
{
    VALUE obj = TypedData_Wrap_Struct(0, &zjit_weak_references_type, NULL);
    rb_gc_declare_weak_references(obj);
    // The weakref values are all shareable, so this is okay.
    RB_OBJ_SET_SHAREABLE(obj);
    return obj;
}

VALUE rb_integer_float_cmp(VALUE x, VALUE y);
VALUE rb_int_plus(VALUE x, VALUE y);
VALUE rb_int_minus(VALUE x, VALUE y);
VALUE rb_int_mul(VALUE x, VALUE y);

static inline bool
zjit_fixnum_exact_double_p(long v)
{
    return v >= -(1L << 53) && v <= (1L << 53);
}

#define DEFINE_ZJIT_NUM_RELOP(name, op) \
VALUE \
rb_zjit_num_##name(VALUE x, VALUE y) \
{ \
    if (FLONUM_P(x)) { \
        double a = RFLOAT_VALUE(x); \
        if (FLONUM_P(y)) { \
            return RBOOL(a op RFLOAT_VALUE(y)); \
        } \
        long v = FIX2LONG(y); \
        if (LIKELY(zjit_fixnum_exact_double_p(v))) { \
            return RBOOL(a op (double)v); \
        } \
        VALUE rel = rb_integer_float_cmp(y, x); \
        return FIXNUM_P(rel) ? RBOOL((-FIX2LONG(rel)) op 0) : Qfalse; \
    } \
    if (FIXNUM_P(y)) { \
        return RBOOL(FIX2LONG(x) op FIX2LONG(y)); \
    } \
    long v = FIX2LONG(x); \
    double b = RFLOAT_VALUE(y); \
    if (LIKELY(zjit_fixnum_exact_double_p(v))) { \
        return RBOOL((double)v op b); \
    } \
    VALUE rel = rb_integer_float_cmp(x, y); \
    return FIXNUM_P(rel) ? RBOOL(FIX2LONG(rel) op 0) : Qfalse; \
}

DEFINE_ZJIT_NUM_RELOP(lt, <)
DEFINE_ZJIT_NUM_RELOP(le, <=)
DEFINE_ZJIT_NUM_RELOP(gt, >)
DEFINE_ZJIT_NUM_RELOP(ge, >=)

VALUE
rb_zjit_num_add(VALUE x, VALUE y)
{
    if (FLONUM_P(x)) return rb_float_plus(x, y);
    if (FLONUM_P(y)) return rb_float_plus(y, x);
    return rb_int_plus(x, y);
}

VALUE
rb_zjit_num_sub(VALUE x, VALUE y)
{
    if (FLONUM_P(x)) return rb_float_minus(x, y);
    if (FLONUM_P(y)) return DBL2NUM((double)FIX2LONG(x) - RFLOAT_VALUE(y));
    return rb_int_minus(x, y);
}

VALUE
rb_zjit_num_mul(VALUE x, VALUE y)
{
    if (FLONUM_P(x)) return rb_float_mul(x, y);
    if (FLONUM_P(y)) return rb_float_mul(y, x);
    return rb_int_mul(x, y);
}

static VALUE
zjit_ancestor_at_depth(VALUE klass, uint16_t depth, uint16_t target_depth)
{
    if (target_depth == depth) return klass;
    VALUE *ary = RCLASS_SUPERCLASSES(klass);
    return ary ? ary[target_depth] : 0;
}

VALUE
rb_zjit_common_superclass(const VALUE *classes, size_t count)
{
    if (count < 2) return 0;
    bool expect_singleton = RCLASS_SINGLETON_P(classes[0]);
    VALUE lca = classes[0];
    if (!RB_TYPE_P(lca, T_CLASS)) return 0;
    uint16_t lca_depth = RCLASS_SUPERCLASS_DEPTH(lca);
    if (lca_depth == 0 || lca_depth == RCLASS_MAX_SUPERCLASS_DEPTH) return 0;

    for (size_t i = 1; i < count; i++) {
        VALUE c = classes[i];
        if (!RB_TYPE_P(c, T_CLASS) || RCLASS_SINGLETON_P(c) != expect_singleton) return 0;
        uint16_t d = RCLASS_SUPERCLASS_DEPTH(c);
        if (d == 0 || d == RCLASS_MAX_SUPERCLASS_DEPTH) return 0;
        uint16_t max_d = lca_depth < d ? lca_depth : d;
        VALUE found = 0;
        for (uint16_t k = max_d; k >= 1; k--) {
            VALUE a0 = zjit_ancestor_at_depth(lca, lca_depth, k);
            VALUE a1 = zjit_ancestor_at_depth(c, d, k);
            if (a0 && a0 == a1) {
                found = a0;
                lca_depth = k;
                break;
            }
        }
        if (!found) return 0;
        lca = found;
    }

    if (!RB_TYPE_P(lca, T_CLASS) || lca == rb_cBasicObject) return 0;
    if (RCLASS_SINGLETON_P(lca)) {
        VALUE attached = RCLASS_ATTACHED_OBJECT(lca);
        if (!RB_TYPE_P(attached, T_CLASS) || RCLASS_SINGLETON_P(attached)) return 0;
    }
    return lca;
}

uint16_t
rb_zjit_class_superclass_depth(VALUE klass)
{
    if (!RB_TYPE_P(klass, T_CLASS)) return 0;
    uint16_t d = RCLASS_SUPERCLASS_DEPTH(klass);
    return d == RCLASS_MAX_SUPERCLASS_DEPTH ? 0 : d;
}

bool
rb_zjit_class_singleton_p(VALUE klass)
{
    return RB_TYPE_P(klass, T_CLASS) && RCLASS_SINGLETON_P(klass);
}

VALUE
rb_zjit_class_super_walk_start(VALUE klass)
{
    if (RB_TYPE_P(klass, T_ICLASS)) {
        return RCLASS_INCLUDER(klass);
    }
    return klass;
}

VALUE
rb_zjit_class_super(VALUE klass)
{
    if (!RB_TYPE_P(klass, T_CLASS) && !RB_TYPE_P(klass, T_ICLASS) && !RB_TYPE_P(klass, T_MODULE)) return Qfalse;
    VALUE super = RCLASS_SUPER(klass);
    return UNDEF_P(super) ? Qfalse : super;
}

static bool
zjit_m_tbl_overrides_def(VALUE klass, ID mid, const rb_method_definition_t *base_def)
{
    struct rb_id_table *mtbl = RCLASS_M_TBL(klass);
    VALUE entry;
    if (!mtbl || !rb_id_table_lookup(mtbl, mid, &entry)) {
        return false;
    }
    const rb_method_entry_t *me = (const rb_method_entry_t *)entry;
    return me->def != base_def;
}

struct zjit_override_check {
    ID mid;
    const rb_method_definition_t *base_def;
    bool check_metaclass;
    bool found;
    uint32_t visited;
};

static bool
zjit_class_and_iclasses_override_def(VALUE sub, const struct zjit_override_check *check)
{
    if (zjit_m_tbl_overrides_def(sub, check->mid, check->base_def)) {
        return true;
    }
    VALUE origin = RCLASS_ORIGIN(sub);
    if (origin != sub && zjit_m_tbl_overrides_def(origin, check->mid, check->base_def)) {
        return true;
    }
    VALUE ic = RCLASS_SUPER(sub);
    while (ic && !UNDEF_P(ic) && RB_TYPE_P(ic, T_ICLASS)) {
        if (ic != origin && zjit_m_tbl_overrides_def(ic, check->mid, check->base_def)) {
            return true;
        }
        ic = RCLASS_SUPER(ic);
    }
    return false;
}

static void
zjit_check_subclass_override(VALUE sub, VALUE arg)
{
    struct zjit_override_check *check = (struct zjit_override_check *)arg;
    if (check->found) return;
    if (++check->visited > 512) {
        check->found = true;
        return;
    }
    if (RB_TYPE_P(sub, T_CLASS)) {
        VALUE target = check->check_metaclass ? RBASIC_CLASS(sub) : sub;
        if (target && RB_TYPE_P(target, T_CLASS) && (!check->check_metaclass || RCLASS_SINGLETON_P(target))) {
            if (zjit_class_and_iclasses_override_def(target, check)) {
                check->found = true;
                return;
            }
        }
        rb_class_foreach_subclass(sub, zjit_check_subclass_override, arg);
    }
    else if (!check->check_metaclass && RB_TYPE_P(sub, T_ICLASS)) {
        if (zjit_m_tbl_overrides_def(sub, check->mid, check->base_def)) {
            check->found = true;
            return;
        }
        rb_class_foreach_subclass(sub, zjit_check_subclass_override, arg);
    }
}

static st_table *zjit_singleton_overridden_mids = NULL;

static enum rb_id_table_iterator_result
zjit_record_mid_i(ID id, VALUE val, void *data)
{
    st_insert(zjit_singleton_overridden_mids, (st_data_t)id, 1);
    return ID_TABLE_CONTINUE;
}

void
rb_zjit_record_singleton_override(VALUE klass, ID mid)
{
    if (!RB_TYPE_P(klass, T_CLASS) || !FL_TEST(klass, FL_SINGLETON)) return;
    VALUE attached = RCLASS_ATTACHED_OBJECT(klass);
    if (RB_TYPE_P(attached, T_CLASS) || RB_TYPE_P(attached, T_MODULE)) return;
    if (!zjit_singleton_overridden_mids) {
        zjit_singleton_overridden_mids = st_init_numtable();
    }
    if (mid != 0) {
        st_insert(zjit_singleton_overridden_mids, (st_data_t)mid, 1);
    }
    else {
        struct rb_id_table *mtbl = RCLASS_M_TBL(klass);
        if (mtbl) rb_id_table_foreach(mtbl, zjit_record_mid_i, NULL);
        VALUE ic = RCLASS_SUPER(klass);
        while (ic && RB_TYPE_P(ic, T_ICLASS)) {
            struct rb_id_table *imtbl = RCLASS_M_TBL(ic);
            if (imtbl) rb_id_table_foreach(imtbl, zjit_record_mid_i, NULL);
            ic = RCLASS_SUPER(ic);
        }
    }
}

bool
rb_zjit_class_has_method_override_p(VALUE superclass, ID mid, bool check_singleton_overrides)
{
    if (!RB_TYPE_P(superclass, T_CLASS)) return true;
    const rb_callable_method_entry_t *cme = rb_callable_method_entry(superclass, mid);
    if (!cme || UNDEFINED_METHOD_ENTRY_P(cme) || !cme->def || cme->def->type == VM_METHOD_TYPE_REFINED) return true;

    struct zjit_override_check check = {
        .mid = mid,
        .base_def = cme->def,
        .check_metaclass = false,
        .found = false,
        .visited = 0,
    };
    if (RCLASS_SINGLETON_P(superclass)) {
        VALUE attached = RCLASS_ATTACHED_OBJECT(superclass);
        if (!RB_TYPE_P(attached, T_CLASS) || RCLASS_SINGLETON_P(attached)) return true;
        check.check_metaclass = true;
        rb_class_foreach_subclass(attached, zjit_check_subclass_override, (VALUE)&check);
    }
    else {
        if (check_singleton_overrides && zjit_singleton_overridden_mids &&
            st_is_member(zjit_singleton_overridden_mids, (st_data_t)mid)) {
            return true;
        }
        rb_class_foreach_subclass(superclass, zjit_check_subclass_override, (VALUE)&check);
    }
    return check.found;
}

VALUE
rb_zjit_widen_superclass(VALUE lca, ID mid)
{
    if (!RB_TYPE_P(lca, T_CLASS)) return lca;
    const rb_callable_method_entry_t *expected_cme = rb_callable_method_entry(lca, mid);
    if (!expected_cme || UNDEFINED_METHOD_ENTRY_P(expected_cme) || !expected_cme->def) return lca;
    bool is_singleton = RCLASS_SINGLETON_P(lca);
    VALUE best = lca;
    VALUE cur = RCLASS_SUPER(lca);
    while (cur && !UNDEF_P(cur)) {
        if (RB_TYPE_P(cur, T_CLASS)) {
            if (cur == rb_cBasicObject || cur == rb_cObject || cur == rb_cModule || cur == rb_cClass) break;
            if (RCLASS_SINGLETON_P(cur) != is_singleton) break;
            if (is_singleton) {
                VALUE attached = RCLASS_ATTACHED_OBJECT(cur);
                if (!RB_TYPE_P(attached, T_CLASS) || RCLASS_SINGLETON_P(attached) || attached == rb_cBasicObject || attached == rb_cObject) break;
            }
            uint16_t d = RCLASS_SUPERCLASS_DEPTH(cur);
            if (d == 0 || d == RCLASS_MAX_SUPERCLASS_DEPTH) break;
            const rb_callable_method_entry_t *cme = rb_callable_method_entry(cur, mid);
            if (!cme || !cme->def || cme->def != expected_cme->def || METHOD_ENTRY_VISI(cme) != METHOD_ENTRY_VISI(expected_cme)) break;
            if (rb_zjit_class_has_method_override_p(cur, mid, false)) break;
            best = cur;
        }
        cur = RCLASS_SUPER(cur);
    }
    return best;
}

bool
rb_zjit_class_is_immediate_ancestor_p(VALUE klass)
{
    return klass == rb_cBasicObject || klass == rb_cObject || klass == rb_cNumeric
        || klass == rb_cInteger || klass == rb_cFloat || klass == rb_cSymbol
        || klass == rb_cNilClass || klass == rb_cTrueClass || klass == rb_cFalseClass;
}

VALUE rb_nil_to_s(VALUE obj);
VALUE rb_true_to_s(VALUE obj);
VALUE rb_false_to_s(VALUE obj);
VALUE rb_int_to_s(int argc, VALUE *argv, VALUE x);
VALUE rb_fix_to_s(VALUE x);
VALUE rb_mod_to_s(VALUE klass);

// Primitives used by zjit.rb. Don't put other functions below, which wouldn't use them.
VALUE rb_zjit_enable(rb_execution_context_t *ec, VALUE self);
VALUE rb_zjit_assert_compiles(rb_execution_context_t *ec, VALUE self);
VALUE rb_zjit_stats(rb_execution_context_t *ec, VALUE self, VALUE target_key);
VALUE rb_zjit_reset_stats_bang(rb_execution_context_t *ec, VALUE self);
VALUE rb_zjit_stats_enabled_p(rb_execution_context_t *ec, VALUE self);
VALUE rb_zjit_print_stats_p(rb_execution_context_t *ec, VALUE self);
VALUE rb_zjit_get_stats_file_path_p(rb_execution_context_t *ec, VALUE self);
VALUE rb_zjit_trace_exit_locations_enabled_p(rb_execution_context_t *ec, VALUE self);
VALUE rb_zjit_get_exit_locations(rb_execution_context_t *ec, VALUE self);

// Preprocessed zjit.rb generated during build
#include "zjit.rbinc"
