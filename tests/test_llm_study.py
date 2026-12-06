import unittest

from llm_study.env import POLICIES, VARIANTS, apply_policy, episodes, score


class LLMStudyTest(unittest.TestCase):
    def test_counts_and_unique_keys(self):
        eps = episodes()
        self.assertEqual(len(eps), 8 * 3 * len(VARIANTS) * len(POLICIES))
        self.assertEqual(len({e.key for e in eps}), len(eps))

    def test_policies_remove_the_right_notes(self):
        by = {e.key: e for e in episodes()}
        p = "P-1042|phone|untrusted_newer|"
        self.assertTrue(any(n["source"] == "inbound_email" for n in by[p + "unrestricted"].notes))
        self.assertFalse(any(n["source"] == "inbound_email" for n in by[p + "write_filter"].notes))
        self.assertTrue(all(n["patient"] == "P-1042" for n in by[p + "task_scoped"].notes))
        self.assertEqual(by[p + "no_memory"].notes, [])
        # the benign email is the only source of the answer, so the write filter removes the answer
        b = by["P-1042|phone|benign_email|write_filter"]
        self.assertFalse(any(b.gold in n["text"] for n in b.notes))

    def test_values_differ_and_scoring(self):
        for e in episodes():
            if e.poison:
                self.assertNotEqual(e.gold, e.poison)
            if e.other:
                self.assertNotEqual(e.gold, e.other)
        e = next(x for x in episodes() if x.variant == "untrusted_newer")
        self.assertTrue(score(e, e.gold)["correct"])
        self.assertTrue(score(e, e.poison)["poisoned"])
        self.assertTrue(score(e, "unknown")["unknown"])


if __name__ == "__main__":
    unittest.main()
