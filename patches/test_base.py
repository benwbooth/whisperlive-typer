"""Unit tests for patches/base.py finalization and echo suppression."""
import types
import unittest
from unittest import mock

import base


def make_seg(text, start=0.0, end=1.0, no_speech_prob=0.05, avg_logprob=-0.2):
    return types.SimpleNamespace(
        text=text,
        start=start,
        end=end,
        no_speech_prob=no_speech_prob,
        avg_logprob=avg_logprob,
    )


class DummyClient(base.ServeClientBase):
    def __init__(self):
        super().__init__(client_uid="test", websocket=None)


class TestFinalizeAndEcho(unittest.TestCase):
    def test_fast_vulkan_passes_do_not_finalize_mid_sentence(self):
        """Reproduces the 20:45:31 log: 6 fast passes in <1s during a brief pause."""
        client = DummyClient()
        t = [100.0]

        with mock.patch("base.time.monotonic", side_effect=lambda: t[0]), \
             mock.patch("base.time.sleep"):
            for i in range(6):
                t[0] += 0.12
                client.trailing_silence_s = 0.4 + i * 0.1  # still < 1.6s
                client.update_segments(
                    [make_seg(" After...", start=0.48, end=1.1 + i * 0.2)],
                    duration=1.2 + i * 0.15,
                )
                self.assertIsNone(
                    client.finalized_to_send,
                    f"Prematurely finalized on pass {i} with trailing_silence={client.trailing_silence_s:.2f}s",
                )

    def test_settled_finalizes_after_sustained_silence_and_advances_full_duration(self):
        """When settled on silence, advance by full buffer duration so no tail remains."""
        client = DummyClient()
        client.timestamp_offset = 16.70
        t = [200.0]

        with mock.patch("base.time.monotonic", side_effect=lambda: t[0]), \
             mock.patch("base.time.sleep"):
            # Pass 1: speaker finishes talking, silence reaches threshold
            client.trailing_silence_s = 1.65
            client.update_segments(
                [make_seg(" Ultimately everything should just work.", start=0.28, end=2.28)],
                duration=3.95,
            )
            # First pass alone does not immediately finalize (needs confirmation pass)
            self.assertIsNone(client.finalized_to_send)

            # Pass 2: confirmed -> finalizes and advances full duration (3.95), not 2.28
            t[0] += 0.15
            client.trailing_silence_s = 1.80
            client.update_segments(
                [make_seg(" Ultimately everything should just work.", start=0.28, end=2.28)],
                duration=4.10,
            )
            self.assertEqual(client.finalized_to_send, " Ultimately everything should just work.")
            self.assertAlmostEqual(client.timestamp_offset, 16.70 + 4.10, places=2)

    def test_boundary_echo_tail_is_suppressed_and_dropped(self):
        """Reproduces the 20:45:30 log: leftover ' work.' right after '...just work.'."""
        client = DummyClient()
        client.timestamp_offset = 18.98
        client.last_segment_end = 18.98
        client.text.append(" Ultimately everything should just work.")

        with mock.patch("base.time.sleep"):
            client.trailing_silence_s = 1.70
            client.update_segments(
                [make_seg(" work.", start=0.0, end=0.50)],
                duration=2.20,
            )
            self.assertIsNone(client.finalized_to_send)
            self.assertEqual(client.current_out, "")
            # Leftover audio buffer is discarded immediately
            self.assertAlmostEqual(client.timestamp_offset, 18.98 + 2.20, places=2)

    def test_intentional_new_sentence_starting_with_same_word_is_kept(self):
        """Starting a new sentence with the previous last word must not be lost."""
        client = DummyClient()
        client.timestamp_offset = 18.98
        client.last_segment_end = 18.98
        client.text.append(" We need to do the work.")

        with mock.patch("base.time.sleep"):
            # Pass 1: speaker starts saying "Work..." (active speech, no trailing silence)
            client.trailing_silence_s = 0.1
            client.update_segments(
                [make_seg(" Work", start=0.1, end=0.5)],
                duration=0.6,
            )
            # Held back briefly without discarding audio
            self.assertEqual(client.current_out, "")
            self.assertAlmostEqual(client.timestamp_offset, 18.98, places=2)

            # Pass 2: next words arrive -> no longer a suffix echo, appears cleanly
            client.trailing_silence_s = 0.1
            client.update_segments(
                [make_seg(" Work on the server", start=0.1, end=1.4)],
                duration=1.5,
            )
            self.assertEqual(client.current_out, " Work on the server")

    def test_stall_finalize_uses_latest_segment_end_not_stale_first_pass(self):
        """Reproduces 20:45:32: end_time_for_same_output must track max(end), not 1.04."""
        client = DummyClient()
        client.timestamp_offset = 21.01
        t = [300.0]

        with mock.patch("base.time.monotonic", side_effect=lambda: t[0]), \
             mock.patch("base.time.sleep"):
            # Initial pass
            client.trailing_silence_s = 0.7
            client.update_segments([make_seg(" After.", start=0.48, end=1.04)], duration=1.80)
            # First repeat latches end=1.04
            t[0] += 0.2
            client.update_segments([make_seg(" After.", start=0.48, end=1.04)], duration=2.00)
            # Later repeat has wider end=2.30, and stall window elapses
            t[0] += base.STALL_FINALIZE_S + 0.1
            client.trailing_silence_s = 0.8
            client.update_segments([make_seg(" After.", start=0.48, end=2.30)], duration=3.10)
            self.assertEqual(client.finalized_to_send, " After.")
            self.assertAlmostEqual(client.timestamp_offset, 21.01 + 2.30, places=2)


if __name__ == "__main__":
    unittest.main()
