import unittest

from robust_reading import ReadingCandidate, RobustReadingFilter


class RobustReadingFilterTests(unittest.TestCase):
    def test_single_large_jump_is_held_then_repeat_is_accepted(self):
        reader=RobustReadingFilter(47.000)
        jump=[ReadingCandidate(47.050,.95,'tracker')]
        first=reader.update(jump,image_confidence=.95,motion_score=.9,now=1.)
        second=reader.update(jump,image_confidence=.95,motion_score=.9,now=1.033)
        self.assertTrue(first.held)
        self.assertTrue(second.accepted)

    def test_low_confidence_keeps_last_stable_value(self):
        reader=RobustReadingFilter(47.063)
        decision=reader.update(
            [ReadingCandidate(47.070,.20,'blur')],
            image_confidence=.20,motion_score=0.,now=1.,
        )
        self.assertTrue(decision.held)
        self.assertAlmostEqual(decision.value_mm,47.063)


if __name__=='__main__':
    unittest.main()
