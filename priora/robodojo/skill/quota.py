"""Account quota snapshots from the same app-server that owns the episode."""
import os
import time


class Quota:
    def __init__(self, transport, provider, floor):
        self.transport = transport
        self.floor = int(floor) if provider == 'openai' and floor is not None else None
        if self.floor is not None and not 0 <= self.floor < 100:
            raise ValueError('PRIORA_QUOTA_FLOOR must be in [0, 99]')
        self.remaining = None
        self.checked = None
        self.waived_until = float(os.environ.get('PRIORA_QUOTA_RESERVE_WAIVED_UNTIL') or 0)

    def update(self, result):
        bucket = (result.get('rateLimitsByLimitId') or {}).get('codex')
        if not bucket:
            bucket = result.get('rateLimits') or {}
            if bucket.get('limitId') not in (None, 'codex'):
                return
        used = [bucket[k]['usedPercent'] for k in ('primary', 'secondary')
                if isinstance((bucket.get(k) or {}).get('usedPercent'), (float, int))]
        if used:
            self.remaining = 100 - max(used)
            self.checked = time.monotonic()

    def exhausted(self):
        if self.floor is None or time.time() < self.waived_until:
            return False
        if self.checked is None or time.monotonic() - self.checked >= 30:
            try:
                snapshot = self.transport.request('account/rateLimits/read', {}, 30)
            except (RuntimeError, TimeoutError) as error:
                message = str(error).lower()
                if not any(part in message for part in ('error sending request', 'rate limit', 'timed out', 'temporarily', '502', '503', '504', 'timeout', 'connection')):
                    raise
                # A failed quota read cannot authorize a fresh turn.
                return True
            self.update(snapshot)
            if self.remaining is None:
                raise RuntimeError('Codex did not supply the selected account quota')
        return self.remaining <= self.floor

    def wait(self, keepalive):
        while self.exhausted():
            if keepalive:
                keepalive()
            time.sleep(30)
