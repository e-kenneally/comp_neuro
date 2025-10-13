# pulled from jupyter notebook

# Import libraries
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm

from compneuro.neurons.hodgkin_huxley_rinzel import HodgkinHuxleyRinzel
from compneuro.utils.signal import spike_detect

np.random.seed(0)  # fix random seed
plt.rcParams["figure.figsize"] = [10, 5]
plt.rcParams["figure.dpi"] = 80

# Implement signal generator that takes in [time, coefficients, order, Bandwidth] as input
# time = time vector
# coefficients = random weights to scale basis functions to vary input
# order = number of terms
# bandwidth = frequency spacing

def bandlmt_sig(time, coefficients, order, bandwidth):
    # signal is weighted sum of complex exponentials
    signal = np.zeros_like(time, dtype=complex)
    for k in range(order):
        signal += coefficients[k] * np.exp(1j * 2 * np.pi * k * bandwidth * time)
    return signal

def winfree(model, coeffs, order, BW, T_total, bias, n_phases, I_ext_func):

    # perterbation size
    eps = 0.1
    t = np.arange(0, T_total, dt)

    # simulate full unperturbed run
    I_ext = np.array([I_ext_func(ti) for ti in t])
    res = model.solve(t, I_ext=I_ext, solver="Euler", verbose=False)

    # pick voltage trace
    if "V" in res:
        Vp = np.asarray(res["V"]).squeeze()
    else:
        Vp = np.asarray(next(iter(res.values()))).squeeze()

    # spike detection
    spk_mask = spike_detect(Vp, height=0)
    spk_inds = np.where(spk_mask)[0]
    spk_times = t[spk_inds]

    if len(spk_times) < 4:
        raise RuntimeError("Not enough spikes to estimate limit cycle :(")

    # take last ISI as limit cycle
    t0, t1 = spk_times[-2], spk_times[-1]
    mask = (t >= t0) & (t < t1)
    t_cycle = t[mask] - t0
    states_cycle = {k: np.asarray(v).squeeze()[mask] for k, v in res.items()}

    period = np.mean(np.diff(spk_times))

    # prepare PRC sampling
    prc = []
    phases = np.linspace(0.001, 1, n_phases, endpoint=False)

    for phi in phases:
        perturb_time = phi * period
        # simulate up to perterbation
        if perturb_time <= 0:
            # nothing to simulate before perturbation: use defaults
            res1 = model.solve(np.array([0.0]), I_ext=np.array([I_ext_func(0.0)]), solver="Euler", verbose=False)
        else:
            t1 = np.arange(0, perturb_time, dt)
            I_ext1 = np.array([I_ext_func(ti) for ti in t1])
            res1 = model.solve(t1, I_ext=I_ext1, solver="Euler", verbose=False)

        # Build flattened y0 from the last timepoint of res1
        vals_last = []
        for arr in res1.values():
            a = np.asarray(arr)
            last = a[..., -1]   # final time sample (handle multi-dim safely)
            vals_last.append(np.ravel(last))
        y0_flat = np.concatenate(vals_last).astype(float)

        # perturb first state 
        y0_flat[0] = y0_flat[0] + eps

        #simulate for 2 periods starting from y0_flat as initial state
        t2 = np.arange(0, 2 * period, dt)
        I_ext2 = np.array([I_ext_func(ti) for ti in t2])

        # Save old state_arr & set model state to y0
        old_state = model.state_arr.copy()
        # reshape y0_flat into model.state_arr shape
        target_shape = model.state_arr.shape

        # assign new state_arr
        model.state_arr = y0_flat.reshape(target_shape).copy()

        # solve starting from this state; don't reset to defaults
        res2 = model.solve(t2, I_ext=I_ext2, solver="Euler", verbose=False, reset_initial_state=False)
        # restore model state regardless of success/failure
        model.state_arr = old_state

        # first state returned
        Vp2 = np.asarray(list(res2.values())[0]).squeeze()

        # detect spikes and measure first post-perturb spike
        spk_mask2 = spike_detect(Vp2, height=0)
        spk_inds2 = np.where(spk_mask2)[0]
        if len(spk_inds2) == 0:
            prc.append(np.nan)
            continue

        spike_time_pert = t2[spk_inds2[0]]
        baseline_next_spike = period
        dT = spike_time_pert - baseline_next_spike
        prc.append(dT / period)

    return period, (t_cycle, states_cycle), np.array(prc), phases

rinzel = HodgkinHuxleyRinzel()
bias = 20.0 

# I could not get it to work without doing this
rinzel.Time_Scale = 1.0
T_total = 200 # ms
dt = .01 # ms

t = np.arange(0, T_total, dt)
I_ext = bias * np.ones_like(t)
res = rinzel.solve(t, I_ext=I_ext, solver="Euler", verbose=False)

Vp = res["V"]

plt.figure(figsize=(10,4))
plt.plot(t, Vp.squeeze())
plt.title("Baseline HH")
plt.xlabel("Time")
plt.ylabel("V")
plt.show()

# Visualize the limit cycle and the PRC along it

import math 

T_total = 200
t = np.arange(0, T_total, dt) 
dt = .001 # ms

# bandwidth: 20Hz - need ms for dt comparison
Omega = 2 * math.pi * 20 / 1000   # rad/ms

# order: 5
M = 5

# amplitude
Sig_Amp = 10

# generate coefficients
am = (np.random.randn(M) + 1j*np.random.randn(M)) / np.sqrt(M)

# gnerate current
I_ext_func = lambda t: bias + np.real(bandlmt_sig(t, am, M, Omega))
rinzel = HodgkinHuxleyRinzel()
rinzel.Time_Scale = 1.0

period, (t_cycle, states_cycle), prc, phases = winfree(
    rinzel, am, M, Omega, T_total, bias, n_phases=50, I_ext_func=I_ext_func)

# Voltage along limit cycle
plt.subplot(1,2,1)
plt.plot(t_cycle / (t_cycle[-1]), states_cycle["V"])
plt.xlabel("phase (normalized)")
plt.ylabel("Limit cycle (V)")
plt.title("V along limit cycle")

# PRC
plt.subplot(1,2,2)
plt.plot(phases, prc, marker='o')
plt.xlabel("phase (normalized)")
plt.ylabel("PRC")
plt.title("PRC")
plt.show()

# Implement the PIF model using the input defined above and the PRC curve computed
from compneuro.base_model import BaseModel
from collections import OrderedDict

## modified from compneuro IF model ##

# Main changes: phi instead of V for phase
# ODE uses stimulus u(t) and PRC (psi)
# spike when phi > T, reset phi goes to zero 
def pif_spike_reset_callback(neuron: "ProjectIntegrateFire"):
    # reset neuron after spike
    
    spike_mask = neuron.states["phi"] >= neuron.params["T"]
    neuron.states["phi"][spike_mask] -= neuron.params["T"]


class ProjectIntegrateFire(BaseModel):
    #PIF neuron model 

    Time_Scale = 1 
    Default_States = OrderedDict(phi=0.0)
    Default_Params = OrderedDict(T=1.0)
    Supported_Solvers = ("Euler",)
    callbacks = (pif_spike_reset_callback,)

    def __init__(self, *args, psi=None, **kwargs):
        
        super().__init__(*args, **kwargs)
        self.psi = psi

    def ode(self, t: float, states: np.ndarray, I_ext: float = None) -> np.ndarray:
        (phi,) = states
        T = float(self.params.get("T", 1.0)) or 1.0
        phase_norm = (phi / T) % 1.0
    
        bias = float(self.params.get("bias", 0.0))
        I_val = 0.0 if I_ext is None else float(I_ext)
        u_t = I_val - bias
    
        psi_val = self.psi(phase_norm) if callable(self.psi) else 0.0
        
        #phase modulation caused by external input
        d_phi = 1.0 + psi_val * u_t
        return np.array([d_phi], dtype=float)


phase_grid = np.linspace(0.0, 1.0, len(prc), endpoint=False)

def psi_from_prc(phase_norm):
    return np.interp(np.mod(phase_norm, 1.0), phase_grid, prc)

# PIF

pif = ProjectIntegrateFire(psi=psi_from_prc)

I_ext = bias + np.real(bandlmt_sig(t, am, M, Omega))

# simulate Rinzel
res_rinzel = rinzel.solve(t, I_ext=I_ext, solver="Euler", verbose=False)
V = res_rinzel["V"].squeeze()

# detect spikes and ISIs
rinzel_mask = spike_detect(V, height=0.0)
rinzel_times = t[np.where(rinzel_mask)[0]]
rinzel_isi = np.diff(rinzel_times)


# pif
pif = ProjectIntegrateFire(psi=psi_from_prc)
pif.params["T"] = period # from winfree
pif.params["bias"] = bias

# simulate PIF 
res_pif = pif.solve(t, I_ext=I_ext, solver="Euler", verbose=False)
phi = res_pif["phi"].squeeze()

# wrapped phase 
phi_wrapped = np.mod(phi, pif.params["T"])

# detect when phase resets (wraps around)
wrap_diff = np.diff(phi_wrapped)
pif_spike_idx = np.where(wrap_diff < -0.5 * pif.params["T"])[0] + 1
pif_times = t[pif_spike_idx]
pif_isi = np.diff(pif_times)


# compare
n = min(len(rinzel_isi), len(pif_isi))
isi_err = pif_isi[:n] - rinzel_isi[:n]

# Plot Rinzel, PIF outputs and compare the Inter-spike intervals

import matplotlib.pyplot as plt

plt.figure(figsize=(12,8))

# Spike rasters
plt.subplot(3,1,1)
plt.plot(t, V, label="Rinzel membrane potential")
plt.vlines(rinzel_times, ymin=min(V), ymax=max(V), color="r", alpha=0.6, label="Rinzel spikes")
plt.vlines(pif_times, ymin=min(V), ymax=max(V), color="b", alpha=0.6, linestyle="--", label="PIF spikes")
plt.legend()
plt.title("Spike Trains: Rinzel vs PIF")

# ISI comparison
plt.subplot(3,1,2)
plt.plot(rinzel_isi, "r-o", label="Rinzel ISI")
plt.plot(pif_isi, "b--o", label="PIF ISI")
plt.ylabel("ISI (s)")
plt.legend()

# ISI error
plt.subplot(3,1,3)
plt.plot(isi_err, "k.-")
plt.axhline(0, color="gray", linestyle="--")
plt.ylabel("ISI Error (PIF - Rinzel)")
plt.xlabel("Spike index")

plt.tight_layout()
plt.show()

# Initalize experiment
# Find a range of amplitude $C$ that is within the range of permissable input current to the Rinzel model.
# Too large and the limit cycle could collapse

pif = ProjectIntegrateFire(psi=psi_from_prc)
pif.params["T"] = period
pif.params["bias"] = bias  # important for using u(t)=I_ext-bias in ode

t_grid = np.arange(0.0, T_total, dt)

#random numbers 
c_list = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])

# return I_EXT_FUNC which interpolates the precomputed u_array on t_grid and adds bias
def make_Iext_from_wave(t_grid, u_array, bias):
    def I_ext_func(t):
        return bias + float(np.interp(t, t_grid, u_array))
    return I_ext_func

# Detect spikes on the chosen state, return spike times after burn_time
# burn time is just lag time to ensure neuron firing regularly
def get_spike_times_from_states(t, states, which='V', height=0.0, burn_time=0.0):
    if which in states:
        trace = states[which]
    else:
        trace = next(iter(states.values()))
    mask = spike_detect(trace, height=height)
    spike_idxs = np.where(mask)[0]
    spike_times = t[spike_idxs]
    # keep only spikes after burn_time
    spike_times = spike_times[spike_times > burn_time]
    return spike_times
    
mu_vals = []
sigma_vals = []
counts_per_c = []

n_trials = 30
burn_time = 50.0  # ms to ignore

for c in c_list:
    all_deltas = []
    n_success = 0

    for trial in range(n_trials):
        rng = np.random.default_rng(trial + 12345)

        # generate random complex Fourier coefficients
        am = rng.normal(size=M) + 1j * rng.normal(size=M)

        # signal
        u = np.real(bandlmt_sig(t_grid, am, M, Omega))
        u -= np.mean(u)
        if np.max(np.abs(u)) == 0:
            continue
        u = (c * u) / np.max(np.abs(u))

        # make I_ext (this is janky but its just modified from my old version)
        I_ext_func = make_Iext_from_wave(t_grid, u, bias)
        I_ext = np.array([I_ext_func(ti) for ti in t_grid])

        # simulate Rinzel 
        res_r = rinzel.solve(t_grid, I_ext=I_ext, solver="Euler", verbose=False)
        rinzel_spk_times = get_spike_times_from_states(t_grid, res_r, which="V", height=0.0, burn_time=burn_time)
        if len(rinzel_spk_times) < 5:
            continue

        # simulate PIF
        res_p = pif.solve(t_grid, I_ext=I_ext, solver="Euler", verbose=False)
        phi = res_p["phi"].squeeze()
        phi_wrapped = np.mod(phi, pif.params["T"])
        wrap_diff = np.diff(phi_wrapped)
        pif_spike_idx = np.where(wrap_diff < -0.5 * pif.params["T"])[0] + 1
        pif_spk_times = t_grid[pif_spike_idx]
        pif_spk_times = pif_spk_times[pif_spk_times > burn_time]

        # match spike counts
        K = min(len(rinzel_spk_times), len(pif_spk_times))
        if K < 4:
            continue

        rt = rinzel_spk_times[:K]
        pt = pif_spk_times[:K]

        deltas = pt - rt
        all_deltas.extend(deltas.tolist())
        n_success += 1

    # stats per c
    if len(all_deltas) == 0:
        mu_vals.append(np.nan)
        sigma_vals.append(np.nan)
    else:
        arr = np.array(all_deltas)
        mu_vals.append(arr.mean())
        sigma_vals.append(arr.std(ddof=0))
    counts_per_c.append(n_success)


plt.figure(figsize=(8, 5))
plt.errorbar(c_list, mu_vals, yerr=sigma_vals, fmt="o-", capsize=4)
plt.xlabel("Input amplitude (c)")
plt.ylabel("Δt")
plt.title("Mean and variability of spike-time difference")
plt.grid(True)
plt.show()

print("Trials per c:", counts_per_c)

# plot
plt.figure(figsize=(8,4))
plt.errorbar(c_list, mu_vals, yerr=sigma_vals, marker='o', capsize=3)
plt.xlabel('Amplitude c)')
plt.ylabel('Mean ISI error')
plt.title(f'Mean std of spike-time differences over {n_trials} trials per c')
plt.grid(True)
plt.show()

# Simulate the PostSynaptic Neuron with a bias current of 20pA
# use dt = 1e-5
# that is in SECONDS

rinzel = HodgkinHuxleyRinzel()
rinzel.Time_Scale = 1.0
#bias = 30
T_total = 600

# in ms!! this = 1e-5 seconds
dt = 0.001
t = np.arange(0, T_total, dt)
I_ext = bias * np.ones_like(t)
res = rinzel.solve(t, I_ext=I_ext, solver="Euler", verbose=False)
V_post = res["V"].squeeze()

# plot the spike train V_post and the stable limit cycle

plt.figure(figsize=(10,4))
plt.plot(t, V_post)
plt.title("Baseline HH postsynaptic")
plt.xlabel("Time")
plt.ylabel("V_post")
plt.show()

R = res["R"].squeeze()

# limit cycle 
plt.plot(V_post, R)
plt.title("Limit cycle postsynaptic")

# extract the time/index of maximum and minimum PRC

T_total = 600
NT_max = 1
t = np.arange(0, T_total, dt)
NT = np.zeros_like(t)

# mark neurotransmitter release at specific times
i_max = np.argmax(prc)
i_min = np.argmin(prc)

phi_max = phases[i_max]
phi_min = phases[i_min]

# actual time of max / min
tk_max = phi_max * period
tk_min = phi_min * period

tk_max = tk_max * 1000 
tk_min = tk_min * 1000

# Neurotransmitter traces
# made them last longer
NT[(t > tk_max) & (t < tk_max + 2)] = NT_max
NT[(t > tk_min) & (t < tk_min + 2)] = NT_max
#NT[(np.abs(t_post - tk_max)).argmin()] = NT_max
#NT[(np.abs(t_post - tk_min)).argmin()] = NT_max

# plot the NT for both conditions

plt.figure(figsize=(10,4))
plt.plot(t, NT, label="NT release")
#plt.axvline(tk_max, color="r", linestyle="--", label="argmax(PRC)")
#plt.axvline(tk_min, color="b", linestyle="--", label="argmin(PRC)")
plt.title("NT concentration=")
plt.xlabel("Time (ms)")
plt.ylabel("NT concentration")
plt.legend()
plt.show()


from python_src.compneuro.synapses.ampa import AMPA

I_ext = bias * np.ones_like(t)


# Compare Rinzel without synapse

syn_ampa = AMPA()

res_syn = syn_ampa.solve(t, I_ext=NT, solver="Euler", verbose=False)
s = res_syn["s"].squeeze()

# conductance
g_syn = syn_ampa.conductance(s)

# run rinzel with bias
rinzel_base = rinzel.solve(t, I_ext=bias * np.ones_like(t), solver="Euler", verbose=False)
V_post_without = rinzel_base["V"].squeeze()

# Synaptic current
I_syn = g_syn * (V_post - syn_ampa.params["E"])

# Total current input to Rinzel neuron
# subtract because excitatory current is inward 
I_total = bias - I_syn  

# simulate rinzel
res_post = rinzel.solve(t, I_ext=I_total, solver="Euler", verbose=False)
V_post_with = res_post["V"].squeeze()

# Plot the synaptic conductance, synaptic current and postsynaptic voltage for each NT
# Compare Rinzel without synapse
t_start, t_end = 400, 600
zoom_mask = (t >= t_start) & (t <= t_end)

# Apply mask to all arrays (only want to plot small part)
t_zoom = t[zoom_mask]
g_zoom = g_syn[zoom_mask]
I_syn_zoom = -I_syn[zoom_mask]
V_with_zoom = np.array(V_post_with)[zoom_mask]
V_without_zoom = np.array(V_post_without)[zoom_mask]
s_zoom = s[zoom_mask]

plt.subplot(3, 1, 1)
plt.plot(t_zoom, g_zoom)
plt.title("Synaptic Conductance (g_syn)")
plt.ylabel("g_syn")

plt.subplot(3, 1, 2)
plt.plot(t_zoom, I_syn_zoom)
plt.title("Synaptic Current (I_syn)")
plt.ylabel("I_syn")

plt.subplot(3, 1, 3)
plt.plot(t_zoom, V_with_zoom, label="with synapse")
plt.plot(t_zoom, V_without_zoom, '--', label="without synapse")
plt.title("Postsynaptic Neuron Voltage (V_post)")
plt.ylabel("V (mV)")
plt.xlabel("Time (ms)")
plt.legend()

plt.tight_layout()
plt.show()

# limit cycle 
plt.plot(V_with_zoom, s_zoom, label="with stimulation")
plt.title("Limit cycle with / without stimulation")
plt.plot(V_without_zoom, s_zoom, label="without stimulation")
plt.legend()
plt.show()

from python_src.compneuro.synapses.gaba_a import GABA_A

c  = NT_max
#spike_state = np.zeros_like(t)
#spike_times = np.array([100, 130, 160])  # example spike times (ms)

# Made NT pulses last longer
NT[:] = 0
NT[(t > tk_max) & (t < tk_max + 2)] = NT_max
NT[(t > tk_min) & (t < tk_min + 2)] = NT_max
#NT[(np.abs(t_post - tk_max)).argmin()] = NT_max
#NT[(np.abs(t_post - tk_min)).argmin()] = NT_max

syn_gaba = GABA_A()
syn_res = syn_gaba.solve(t, I_ext=NT, solver="Euler", verbose=False)

# gating variable and conductance
s_vals = syn_res["s"].squeeze()

# conductance
g_vals = syn_gaba.conductance(s)

# Synaptic current
I_syn = g_syn * (V_post - syn_gaba.params["E"])

# Total current input to Rinzel neuron
# subtract because excitatory current is inward 
I_total = bias - I_syn  

# simulate rinzel
res_post = rinzel.solve(t, I_ext=I_total, solver="Euler", verbose=False)
V_post_with = res_post["V"].squeeze()

t_start, t_end = 400, 600
zoom_mask = (t >= t_start) & (t <= t_end)

# Apply mask to all arrays (only want to plot small part)
t_zoom = t[zoom_mask]
g_zoom = g_vals[zoom_mask]
I_syn_zoom = -I_syn[zoom_mask]
V_with_zoom = np.array(V_post_with)[zoom_mask]
V_without_zoom = np.array(V_post_without)[zoom_mask]
s_zoom = s_vals[zoom_mask]

plt.subplot(3, 1, 1)
plt.plot(t_zoom, g_zoom)
plt.title("GABA Synaptic Conductance (g_syn)")
plt.ylabel("g_syn")

plt.subplot(3, 1, 2)
plt.plot(t_zoom, I_syn_zoom)
plt.title("Synaptic Current (I_syn)")
plt.ylabel("I_syn")

plt.subplot(3, 1, 3)
plt.plot(t_zoom, V_with_zoom, label="with synapse")
plt.plot(t_zoom, V_without_zoom, '--', label="without synapse")
plt.title("Postsynaptic Neuron Voltage (V_post)")
plt.ylabel("V (mV)")
plt.xlabel("Time (ms)")
plt.legend()

plt.tight_layout()
plt.show()

V_with_zoom = np.nan_to_num(V_with_zoom, nan=0.0, posinf=0.0, neginf=0.0)
V_without_zoom = np.nan_to_num(V_without_zoom, nan=0.0, posinf=0.0, neginf=0.0)

# limit cycle 
#plt.plot(V_with_zoom, s_zoom, label="with stimulation")
#plt.title("Limit cycle with / without stimulation")
#plt.plot(V_without_zoom, s_zoom, label="without stimulation")
#plt.legend()
#plt.show()
