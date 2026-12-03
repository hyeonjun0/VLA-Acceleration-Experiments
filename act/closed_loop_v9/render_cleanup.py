"""Free GL resources only in the context that owns them.

The installed robosuite destructor calls MjrContext.free before making its
own EGL context current. A delayed cyclic-GC cleanup can otherwise delete GL
object IDs in a different, active renderer. Keep the patch local to this pilot.
"""

cleanup_events = []


def install():
    from robosuite.utils.binding_utils import MjRenderContext

    if getattr(MjRenderContext, "_owned_context_cleanup", False):
        return
    original = MjRenderContext.__del__

    def owned_cleanup(self):
        context = getattr(self, "gl_ctx", None)
        if context is not None:
            context.make_current()
        cleanup_events.append(dict(context_id=id(self), made_owner_current=context is not None))
        original(self)

    MjRenderContext.__del__ = owned_cleanup
    MjRenderContext._owned_context_cleanup = True
