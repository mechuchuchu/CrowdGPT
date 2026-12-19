"""Coordinator retries with caller-supplied HTTP, waits and cancellation."""

# Inline in client.py below this line.
def coordinator_urls(primary, configured):
    """Keep the primary first and preserve the configured fallback order."""
    urls = [str(primary).rstrip("/")]
    for item in (configured or "").split(","):
        item = item.strip().rstrip("/")
        if item and item not in urls:
            urls.append(item)
    return urls


def _failover_url(url, urls):
    """Advance a matching coordinator URL, preserving its path and query."""
    for i, base in enumerate(urls):
        if url.startswith(base):
            return urls[(i + 1) % len(urls)] + url[len(base):]
    return url


def get_with_failover(urls, path, *, get, sleep, stopped, emit, retries, **request):
    """Rotate only on exceptions. The task or heartbeat caller handles HTTP errors."""
    current = urls[0]
    for attempt in range(max(1, int(retries))):
        if stopped():
            raise KeyboardInterrupt("Stop requested")
        try:
            return get(f"{current}{path}", **request)
        except Exception as exc:
            last = exc
            nxt = _failover_url(current, urls)
            if emit is not None:
                target = f" on {nxt}" if nxt != current else ""
                emit("log", f"GET retry {attempt + 1}/{retries}{target}: {exc}")
            current = nxt
            if stopped():
                raise KeyboardInterrupt("Stop requested")
            sleep(min(2, 2 ** attempt))
    raise RuntimeError(f"GET {path} failed on every orchestrator: {last}")


def _post_retry_delay(status, headers, transient_waits, budget_s):
    """Return the same-node delay, or None to let the caller handle the response."""
    # Finalize probes handle 409 and unanswered requests in their own loop.
    codes = (429, 503) if budget_s is None else (409, 429, 500, 502, 503, 504, 524)
    if status not in codes:
        return None
    if headers:
        try:
            return max(1, int(headers.get("Retry-After")))
        except (TypeError, ValueError):
            pass
    return min(60, 5 * 2 ** transient_waits)


def post_json_with_retry(urls, url, payload, headers, *, post, wait, stopped, emit,
                         timeout, retries, max_total_wait_s, quiet, budget_s):
    """Init budgets count requested waits. Ordinary POSTs bound failed attempts."""
    limit_s = max_total_wait_s if budget_s is None else budget_s
    total_waited = 0.0
    transient_waits = failures = 0
    current = url
    while True:
        if stopped():
            raise KeyboardInterrupt("Stop requested")
        try:
            response = post(current, json=payload, headers=headers, timeout=timeout)
            status = response.status_code
            delay = _post_retry_delay(status, getattr(response, "headers", None), transient_waits, budget_s)
            if delay is not None:
                if total_waited + delay > limit_s:
                    return response
                emit("log", f"⏳ {status} {current}; waiting {delay}s")
                if wait(min(delay, 3600)):
                    raise KeyboardInterrupt("Stop requested")
                total_waited += delay
                transient_waits += 1
                continue
            if 400 <= status < 500:
                # Preserve the coordinator's refusal body for the UI.
                try:
                    detail = response.json().get("detail")
                except Exception:
                    detail = None
                if status not in quiet:
                    emit("log", f"❌ {status} refused by {current}: "
                                f"{detail if detail is not None else response.text[:300]}")
                if status not in (408, 425):
                    return response
            response.raise_for_status()
            return response
        except Exception as exc:
            failures += 1
            exhausted = failures >= retries if budget_s is None else total_waited >= budget_s
            if exhausted:
                last = exc
                break
            delay = min(20 if budget_s is None else 60, 2 ** failures)
            nxt = _failover_url(current, urls)
            target = f" on {nxt}" if nxt != current else ""
            emit("log", f"POST retry {failures}/{retries}{target}: {exc}")
            current = nxt
            if wait(delay):
                raise KeyboardInterrupt("Stop requested")
            total_waited += delay
    raise RuntimeError(f"POST {url} failed: {last}")
