# Rollback procedure for the staging migration

Before any write-breaking change, confirm three things: a snapshot exists, the
rollback command has been run once in a non-production environment, and the owner
is reachable for the duration of the window.

The rollback itself is a single command against the previous snapshot. It takes
about four minutes. Do not run it while writes are still in flight; stop the writer
first.

Owner: whoever scheduled the window. If that person is unreachable, the change does
not proceed.
