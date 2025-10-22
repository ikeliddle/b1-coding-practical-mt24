"""Small grid search over PD gains.

This tries combinations of Kp and Kd and reports MSE/MAE vs the reference.
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Project root
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from uuv_mission.dynamic import Mission, Submarine, ClosedLoop
from uuv_mission.control import PDController


def run_sim(controller, mission, seed=0):
    np.random.seed(seed)
    sub = Submarine()
    cl = ClosedLoop(sub, controller)
    traj = cl.simulate_with_random_disturbances(mission, variance=0.5)
    depths = traj.position[:, 1]
    ref = mission.reference
    mse = np.mean((ref - depths)**2)
    mae = np.mean(np.abs(ref - depths))
    return mse, mae, depths


def main():
    csv_path = os.path.join(project_root, 'data', 'mission.csv')
    mission = Mission.from_csv(csv_path)

    # Baseline
    base = PDController()
    mse_base, mae_base, depths_base = run_sim(base, mission, seed=0)

    # grid ranges around baseline
    Kp_vals = [0.05, 0.1, 0.15, 0.2, 0.25]
    Kd_vals = [0.2, 0.4, 0.6, 0.8]

    results = []
    for Kp, Kd in itertools.product(Kp_vals, Kd_vals):
        ctl = PDController(Kp=Kp, Kd=Kd)
        mse, mae, depths = run_sim(ctl, mission, seed=0)
        results.append({'Kp': Kp, 'Kd': Kd, 'MSE': mse, 'MAE': mae})

    df = pd.DataFrame(results)
    out_csv = os.path.join(project_root, 'grid_search_results.csv')
    df.to_csv(out_csv, index=False)

    # find best (lowest MSE)
    best = df.loc[df['MSE'].idxmin()]
    print('Baseline MSE: {:.4f}, MAE: {:.4f}'.format(mse_base, mae_base))
    print('Best grid result: Kp={:.3f}, Kd={:.3f}, MSE={:.4f}, MAE={:.4f}'.format(
        best['Kp'], best['Kd'], best['MSE'], best['MAE']
    ))

    # simulate best controller to get depths
    best_ctl = PDController(Kp=float(best['Kp']), Kd=float(best['Kd']))
    _, _, depths_best = run_sim(best_ctl, mission, seed=0)

    # plot baseline vs best
    t = np.arange(len(mission.reference))
    plt.figure(figsize=(10,5))
    plt.plot(t, mission.reference, 'k--', label='Reference')
    plt.plot(t, depths_base, label=f'Baseline (MSE={mse_base:.3f})')
    plt.plot(t, depths_best, label=f'Best (Kp={best["Kp"]},Kd={best["Kd"]}, MSE={best["MSE"]:.3f})')
    plt.legend()
    plt.xlabel('Time step')
    plt.ylabel('Depth')
    out_png = os.path.join(project_root, 'grid_search_best.png')
    plt.savefig(out_png)
    print(f'Saved results to {out_csv} and plot to {out_png}')

if __name__ == '__main__':
    main()
