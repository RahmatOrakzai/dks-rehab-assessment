"""E4b for the final method: same degraded skeletons as exp_noise.py (same seed), scored with exp_v2.
Usage: python exp_noise_final.py <uiprmd|rehab3d> <sigma_cm> <dropout_frac> <out.csv>"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_main, exp_v2
from exp_noise import degrade

if __name__ == '__main__':
    name, sigma, drop, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    exp_v2.load = lambda n: degrade(exp_main.load(n), sigma, drop)
    exp_v2.main(name, out)
