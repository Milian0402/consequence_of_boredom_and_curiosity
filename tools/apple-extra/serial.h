// Run every submitted work item on the caller. The upstream implementation
// uses dispatch_apply even for some single-cluster shapes. Keep its dynamic
// task counters, scheduling, allocations, packing and arithmetic intact.
#include <dispatch/dispatch.h>
static inline void serial_apply(size_t count, dispatch_queue_t queue, void (^work)(size_t))
{
    (void)queue;
    for (size_t i = 0; i < count; ++i) work(i);
}
#undef dispatch_apply
#define dispatch_apply serial_apply
