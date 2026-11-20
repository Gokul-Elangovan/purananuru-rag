import unittest

try:
    import sarvamai
    SARVAM_AVAILABLE = True
except ImportError:
    SARVAM_AVAILABLE = False


class TestSarvamIntegration(unittest.TestCase):
    @unittest.skipUnless(SARVAM_AVAILABLE, "sarvamai SDK not installed")
    def test_sarvam_direct(self):
        pass

