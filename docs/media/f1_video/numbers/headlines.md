# Headline options for the post (each supported by numbers.json)

Exactly three. The car makes lift (Cl +0.39), so none claims downforce for the whole car, and none says it matches a real F1 car (the run is at Re 2,750; a real F1 car at 200–300 km/h is at Re 20–30 million). Every number is a numbers.json display string filled in by compute_numbers.py.

1. **I built a wind tunnel from scratch and put an F1 car in it.** (the user's; on screen in B1)
   - claims nothing numeric.
2. **I wrote a wind tunnel from scratch: 3.9 million cells, 12,000 steps, 86 minutes on 4 CPU cores.**
   - cells, steps, wall_time, cores (car2/runs/s40_re2750/summary.json, written by car2/car_run.py). The minutes are the force run's; the smoke in the video comes from a further 113-minute run (199 minutes in all).
3. **My simulated F1 car makes lift at Re 2,750: Cd 1.95, Cl +0.39, and its wings make no net downforce.**
   - cd, cl (mean of steps 6,000–12,000, history.npz), re (summary.json), claim.wings_no_net_downforce (min +0.021, max +0.128, both grids, every pressure reference). Cd and Cl are the Size-40 values; on Size 30 they are 1.98 and +0.49: the lift sign holds on both grids, the second decimal of Cl does not. The rear wing alone makes a little downforce (−0.026). Cd and Cl are for this confined tunnel (5.7% blockage) at Re 2,750, not open-road or real-car values; 'no net downforce' is for Re 2,750 (the rejected higher-Re attempts, numerically invalid, gave net wing downforce: front + rear −0.055 at Re 5,500).
