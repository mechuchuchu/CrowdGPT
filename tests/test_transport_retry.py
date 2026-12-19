"""Standalone coordinator retry tests without the client or HTTP stack."""
import unittest
from unittest.mock import Mock, call

from crowdgpt_client.transport import retry


A = "https://a.invalid"
B = "https://b.invalid"


def response(status, **headers):
    result = Mock(status_code=status, headers=headers)
    if status >= 400:
        result.raise_for_status.side_effect = OSError(str(status))
    return result


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.urls = retry.coordinator_urls(A + "/", f" {B}/, , {A}, {B}")
        self.wait = Mock(return_value=False)
        self.post = Mock()
        self.log = Mock()

    def submit(self, *replies, budget=None, retries=1):
        self.post.side_effect = replies
        return retry.post_json_with_retry(
            self.urls, A + "/submit", {"taskId": "t"}, {"X-Client-Version": "v"},
            post=self.post, wait=self.wait, stopped=lambda: False, emit=self.log,
            timeout=60, retries=retries, max_total_wait_s=7200, quiet=(409,), budget_s=budget,
        )

    def test_get_preserves_query_and_returns_first_http_response(self):
        self.assertEqual(self.urls, [A, B])
        busy = response(503)
        get = Mock(side_effect=[TimeoutError(), ConnectionError(), busy])
        result = retry.get_with_failover(
            self.urls, "/task?format=bf16", get=get, sleep=self.wait, stopped=lambda: False,
            emit=None, retries=3, params={"taskId": "t"},
        )
        self.assertIs(result, busy)
        self.assertEqual(get.call_args_list, [call(host + "/task?format=bf16", params={"taskId": "t"})
                                              for host in (A, B, A)])
        self.assertEqual(self.wait.call_args_list, [call(1), call(2)])

    def test_init_shares_wait_budget_across_rotation_and_http_retries(self):
        busy = response(524)
        result = self.submit(response(429, **{"Retry-After": "3"}), TimeoutError(),
                             response(409, **{"Retry-After": "invalid"}), busy, budget=15)
        self.assertIs(result, busy)
        self.assertEqual(self.wait.call_args_list, [call(3), call(2), call(10)])
        self.assertEqual(self.post.call_args_list, [
            call(host + "/submit", json={"taskId": "t"}, headers={"X-Client-Version": "v"}, timeout=60)
            for host in (A, A, B, B)
        ])

    def test_finalize_leaves_conflict_for_caller_after_same_node_wait(self):
        conflict = response(409)
        result = self.submit(response(503, **{"Retry-After": "0"}), conflict)
        self.assertIs(result, conflict)
        self.wait.assert_called_once_with(1)
        self.assertEqual(self.post.call_args_list[0], self.post.call_args_list[1])
        self.log.assert_called_once()

    def test_single_finalize_probe_does_not_rotate_on_server_error(self):
        with self.assertRaisesRegex(RuntimeError, "502"):
            self.submit(response(502))
        self.post.assert_called_once()
        self.wait.assert_not_called()

    def test_stop_during_retry_ends_request_before_rotation(self):
        self.wait.return_value = True
        with self.assertRaises(KeyboardInterrupt):
            self.submit(TimeoutError(), retries=2)
        self.post.assert_called_once()
        self.wait.assert_called_once_with(2)
