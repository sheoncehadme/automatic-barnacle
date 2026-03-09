# test_env.py (temporary version to bypass lint)
import sys
import os
import numpy.random as random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from env.pitch_env import PitchEnv
# ... rest of your test code ...

if __name__ == "__main__":
    env = PitchEnv()
    print("Reset done")

    # Dummy bidding (just pick highest possible sometimes)
    for _ in range(4):
        legal = env.legal_bids(env.current_player)
        bid = max(legal) if random.random() < 0.6 else 0
        env.make_bid(env.current_player, bid)
        env.current_player = (env.current_player + 1) % 4

    env.advance_phase()  # to discard
    env.advance_phase()  # to kitty
    env.advance_phase()  # to play

    env.render()