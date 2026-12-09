"""Protocol and computation limits for the shared phrase model."""

# Symbols are zero-based contiguous integer indices, as in cdfvault.
MAX_ALPHABET_SIZE = 1 << 20
MAX_PHRASES = 1 << 20
MAX_PHRASE_LENGTH = 1 << 20
MAX_FRAME_LENGTH = 1 << 20
MAX_FRAMES = 1 << 16

# Caller-specified integer frequency scale (sum of the quantized frequencies).
DEFAULT_PRECISION = 4096
MAX_PRECISION = 1 << 24

# EM safety caps.
MAX_EM_ITERATIONS = 10000
EM_TOLERANCE = 1e-13
CLOSURE_PASSES = 64

ARCHIVE_MAGIC = b'PHV1'
MODEL_MAGIC = b'PMV1'
FRAME_MAGIC = b'PFR1'
JSON_FORMAT = 'phrasevault-json/1'
