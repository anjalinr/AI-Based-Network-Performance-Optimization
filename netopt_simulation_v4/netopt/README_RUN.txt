AI-Based Network Performance Optimization: Classical vs ML Approach
===================================================================
Files
  netopt_simulation.ipynb   the notebook: run all cells (Kernel > Restart & Run All)
  sim.py                    measurement-driven single-cell 5G resource-allocation simulator
  methods.py                fixed-threshold rule, capacity-aware rule, Decision Tree
  lean.py                   test sets, metrics, timing, repeated-seed experiment
  real_traces.npz           measured traces prepared from the public dataset (see below)
  prepare_real_data.py      how real_traces.npz was made from the original dataset (optional to run)
  data/ results/ figures/   filled when the notebook runs

Data source
  Raca, Quinlan, Zahran, Sreenan et al., "Beyond Throughput, The Next Generation: A 5G Dataset with Channel and
  Context Metrics", ACM MMSys 2020, github.com/uccmisl/5Gdataset (5G-production-dataset.zip).
  Used: per-second DL_bitrate of Netflix and Amazon Prime sessions, and per-second CQI.
  Filtering: only NetworkMode == 5G rows; rows with the same timestamp merged; continuous 5G segments only
  (a new segment starts after any non-5G row or gap > 2 s); segments shorter than 30 s dropped; CQI 0 kept as 0.
  DL_bitrate is the application-layer download rate measured at the device; it is replayed as the traffic-intensity
  trace of each simulated user (a proxy for offered traffic, not a direct measurement of demand).

Main assumptions (all in sim.PARAMS)
  80 MHz carrier, 20 % overhead, 10 ms scheduler step, equal resource share among users with queued data,
  500 kB drop-tail buffer per user, Poisson packet arrivals, fixed 5 ms delay, 3GPP TS 38.214 CQI table 1.
  No PRB grid, HARQ, BLER or neighbouring-cell interference. QoS: estimated mean latency <= 50 ms and loss <= 1 %.
  Latency is estimated from queue occupancy with Little's law plus the fixed delay.
  "Allocated share" is the average chosen carrier share, not measured PRB occupancy.
  The reference policy ("Oracle") is the smallest allocation meeting QoS in at least 10 of 12 simulated
  realisations of the same state; it is a simulation-derived reference, not a guaranteed optimum.

How to run (Windows)
  1. Open this folder, click the address bar, type cmd, press Enter.
  2. py -3.13 -m pip install -r requirements.txt
  3. py -3.13 -m notebook     then open netopt_simulation.ipynb and choose Kernel > Restart & Run All.
  First run compiles the simulator (numba), which takes a short while. N_SEEDS in section 12 sets the repeats.
