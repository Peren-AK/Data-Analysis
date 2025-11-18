r"""
Module for Monte-Carlo simulations using the Metropolis Algorithm
"""

import numpy as np
import sys
from tqdm import tqdm


def sample_uniform_bounding_box(rng, state, delta):
    r"""Function to generate new state by adding random shift to old state

    Generates new state by uniformly sampling within a rectangular bounding box


    Args:
      rng   : Random state generator
      state : current state
      delta : step size for updating state
    """
    return state + rng.uniform(low=-1.0, high=1.0, size=state.shape) * delta


def scale_step_size(delta, ratio, target=0.5):
    r"""Function to update the step size parameters for a sample_state function"""
    if ratio > target:
        delta = delta * 1.05
    else:
        delta = delta * 0.95
    return delta


def as_array(x):
    r"""Function to return input as array, removing axes of length 1"""
    return np.squeeze(np.array(x))


def monte_carlo(
    key,
    init_state,
    init_delta,
    ndraws,
    ntune_iter,
    ntune_steps,
    energy_fn,
    args=(),
    sample_fn=sample_uniform_bounding_box,
    delta_fn=scale_step_size,
):
    r"""Monte Carlo simulation with Mentropolis Algorithm

    Args:
      key        : integer key to initialize the Random number generator
      init_state : initial state of the system
      init_delta : initial MC step sizes
      ndraws     : number of samples to draw
      ntune_iter : number of tuning iterations for delta
      ntune_steps: number of tuning steps for delta
      energy_fn  : function to compute energy of a state `energy_fn(s, *args)`
      energy_args: tuple of extra arguments to energy function
      sample_fn  : function to generate new candidate states `sample_fn(rng, s, delta)`
      delta_fn   : function to update delta params `delta_fn(delta, ratio)`
    Returns:
      list of states [s_1, s_2, ..., s_ndraws] and final delta [delta_1, ...]
    """
    rng = np.random.default_rng(key)

    def mc_step(naccept, state, energy, delta):
        r"""Function to perform a single MC step

        Args:
          naccept : current acceptance number
          state   : current state
          energy  : energy of current state
          delta   : step size for sample_fn

        Returns:
          naccept, state, energy
        """
        trial_state = sample_fn(rng, state, delta)  # new candidate state
        trial_energy = energy_fn(trial_state, *args)  # energy of candidate stated
        if (trial_energy < energy) or (rng.random() < np.exp(-(trial_energy - energy))):
            naccept = naccept + 1
            state, energy = trial_state, trial_energy
        return naccept, state, energy

    state, delta = as_array(init_state), as_array(init_delta)
    if np.ndim(state) != np.ndim(delta):  # make state and delta compatible
        delta = np.ones_like(state) * delta

    # equilibration run to tune delta
    energy = energy_fn(state, *args)
    dim = len(state)
    pbar = tqdm(range(ntune_iter))
    for i in pbar:
        for d in range(dim):
            naccept = 0
            for j in range(ntune_steps):
                naccept, state, energy = mc_step(naccept, state, energy, delta)
            k = rng.choice(dim)
            delta[k] = delta_fn(delta[k], naccept / ntune_steps)
        pbar.set_postfix({'acc_ratio': naccept / ntune_steps})

    # production run
    trace = []
    naccept = 0
    pbar = tqdm(range(ndraws))
    for i in pbar:
        naccept, state, energy = mc_step(naccept, state, energy, delta)
        trace.append(state)
    dout = ''
    for di in delta:
        dout = dout + f'{di:.3e}, '
    pbar.write(f'Step size    = [{dout[:-2]}]', file=sys.stderr)
    pbar.write(f'Accept ratio = {naccept/ndraws:.3f}', file=sys.stderr)
    pbar.close()
    return as_array(trace)
