#!/bin/sh
# Run "$@" holding a sleep inhibitor when polkit grants one (an active login
# session). At boot, before anyone logs in, polkit refuses it ("interactive
# authentication required") and a hard `systemd-inhibit` would fail the service
# into its restart limit; run without the inhibitor then.
if systemd-inhibit --what=sleep --who="$WHO" --why="$WHY" --mode=block true 2>/dev/null; then
    exec systemd-inhibit --what=sleep --who="$WHO" --why="$WHY" --mode=block "$@"
fi
echo "no sleep inhibitor (not granted before login); running without one" >&2
exec "$@"
