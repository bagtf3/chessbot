import os
import tempfile

# set before xerces loads .env, so no test can write to the real shard folder
os.environ["LC0_BRP_SHARD_PATH"] = os.path.join(tempfile.gettempdir(), "xerces_test_lc0_shards")
