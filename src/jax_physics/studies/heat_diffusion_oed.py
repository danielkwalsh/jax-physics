
from typing import final
import jax
import jax.numpy as jnp

# Physical and numerical parameters
nx = ny = 32
h = 1.0 / nx
dt = 1e-4
N = 100

# Nominal diffusivity for experimental design
alpha_nominal = 0.5

# Measurement noise standard deviation
sigma = 0.01

# Initial temperature distribution
x = jnp.arange(nx) * h
y = jnp.arange(ny) * h
X, Y = jnp.meshgrid(x, y, indexing="ij")

T0 = jnp.exp(
    -((X - 0.5)**2 + (Y - 0.5)**2) / 0.02
)
# T0 = jnp.exp(
#     -((X - 0.5)**2 + (Y - 0.5)**2) / 0.002
# ) # Narrower peak

# Your implementation begins here.
def discrete_laplacian(T, h):
    above = jnp.roll(T, 1, axis=0)
    below = jnp.roll(T, -1, axis=0)
    left = jnp.roll(T, 1, axis=1)
    right = jnp.roll(T, -1, axis=1)
    return (above + below + left + right - 4*T) / h**2

def pde_rhs(T, alpha, h):
    return alpha * discrete_laplacian(T, h)

def one_step(T, alpha, h, dt):
    T_next =  T + dt * pde_rhs(T, alpha, h)
    return T_next

# Part 1:
def forward_simulation(T0, alpha, h, dt, N):
    def f(T, _):
        result = one_step(T, alpha, h, dt)
        return (result, result)
    carry, accumulated = jax.lax.scan(f, T0, length=N)
    return accumulated


# Part 2: forward-mode makes the most sense here since theres only one input so we can compute the gradient in a single forward pass:
sensitivity_field = jax.jacfwd(forward_simulation, argnums=1)
evaluated_sensitivity_field = sensitivity_field(T0, alpha_nominal, h, dt, N)[-1]
print(f"shape: {evaluated_sensitivity_field.shape}")
# Part 3:
fischer_information = 1/sigma**2 * (evaluated_sensitivity_field)**2

# Part 4: Select optimal sensor location. Let's simply find the point with highest Fisher Information
best_measurement_indices = jnp.unravel_index(jnp.argmax(fischer_information), fischer_information.shape)
best_measurement_coordinates = (X[*best_measurement_indices], Y[*best_measurement_indices])
sensitivity = evaluated_sensitivity_field[*best_measurement_indices]
fischer_information_at_best = fischer_information[*best_measurement_indices]

print(f"best measurement indices: {best_measurement_indices}")
print(f"best measurement coordinates: {best_measurement_coordinates}")
print(f"sensitivity: {sensitivity}")
print(f"fischer information at best: {fischer_information_at_best}")


# Part 5, JIT compilation:
# Let's compile the forward simulation:
forward_simulation_jit = jax.jit(forward_simulation, static_argnums=4)

# Now we can call it:
forward_simulation_jit_result = forward_simulation_jit(T0, alpha_nominal, h, dt, N)
forward_simulation_non_jit_result = forward_simulation(T0, alpha_nominal, h, dt, N)
print(forward_simulation_jit_result)
print(f"results are close: {jnp.allclose(forward_simulation_jit_result, forward_simulation_non_jit_result)}")


####### PART 2 #######

import jax
import jax.numpy as jnp

# Experimental configuration
alpha_true = 0.6
sigma = 0.01
num_measurements = 20

sensor_index = (16, 16)

# Reproducible random seed
key = jax.random.key(2026)

# Your implementation begins here.
full_true_simulation = forward_simulation(T0, alpha_true, h, dt, N)
# Part 1:
unnoised_observation = full_true_simulation[-1, *sensor_index]

# Part 2 and 3:
def add_noise(val, sigma, draws, key):
    carry_key, internal_key = jax.random.split(key)
    return carry_key, val + sigma * jax.random.normal(internal_key, shape=(draws, *val.shape))

next_key, noisy_measurements = add_noise(unnoised_observation, sigma, 20, key)

print(f"noisy_measurements.shape: {noisy_measurements.shape}")

# Part 4: batching
def f(key, _):
    new_key, out = add_noise(unnoised_observation, sigma, 20, key)
    return new_key, out
new_key, experiments = jax.lax.scan(f, next_key, length=10)

print(f"experiments: {experiments}")
print(f"experiments.shape: {experiments.shape}")
print(f"unnoised_true_sensor_value: {unnoised_observation}")
print(f"mean of first experiment: {jnp.mean(experiments, axis=1)[0]}")
print(f"standard deviation of first experiment: {jnp.std(experiments, axis=1, ddof=1)[0]}")

# Question A: Why does JAX require explicit management of PRNG keys rather than implicitly advancing a global random state?
# Answer A: because JAX is based on the idea of functional programming, where all state is made explicit. It's a design choice.
# Question B: Does generating 20 measurements of the same final temperature provide the same information as observing the temperature at 20 different spatial locations? Explain.
# Answer B: We can learn more by measuring the same final temperature rather than measuring a bunch of different spatial locations, since we can keep measuring the same high-information point at each experiment. 


####### PART 3 #######

# Let me redefine the simulation here to make my life easier:
def my_simulation(alpha): #I'm capturing everything besides alpha to make my life easier.
    full_true_simulation = forward_simulation(T0, alpha, h, dt, N)
    return full_true_simulation[-1, *sensor_index]

def inverse_problem_objective(alpha, sigma, y):
    return 1/(2*sigma**2) * jnp.sum((y - my_simulation(alpha))**2)

import optax

# Let's set up the optimizer:
learning_rate = 0.03
optimizer = optax.adam(learning_rate=learning_rate)
alpha_0 = jnp.array(0.4)
opt_state0 = optimizer.init(alpha_0)

def optimization_step(carry, _):
    alpha, opt_state = carry
    value, grad = jax.value_and_grad(lambda a: inverse_problem_objective(a, sigma, noisy_measurements))(alpha)
    updates, opt_state = optimizer.update(grad, opt_state, alpha)
    new_alpha = optax.apply_updates(alpha, updates)
    return (new_alpha, opt_state), new_alpha # might as well pass through the loss at this step.


# Now we just need to repeat this optimization step using scan:

def run_optimization(start_alpha, N):
    final_carry, alphas = jax.lax.scan(optimization_step, (start_alpha, opt_state0), length=N)
    alpha_final, _ = final_carry
    final_loss = inverse_problem_objective(alpha_final, sigma, noisy_measurements)
    return alpha_final, alphas, final_loss # Return final loss as second return value

run_optimization_jit = jax.jit(run_optimization, static_argnums=1)
alpha_final, alphas, final_loss = run_optimization_jit(alpha_0, 100)

def yes_no_helper(condition):
     return 'Yes' if condition.all() else 'No'

def alpha_in_bounds(alpha):
    not_above_max = jnp.less_equal(alpha, 0.8)
    not_below_min = jnp.greater_equal(alpha, 0.1)
    return jnp.logical_and(not_above_max, not_below_min)

print(f"alpha_final: {alpha_final}")
print(f"final_loss: {final_loss}")
print(f"Are all alpha steps within bounds? Answer: {yes_no_helper(alpha_in_bounds(alphas))}")
# Now it's time to compute the Hessian at this resulting value:
hessian = jax.jacrev(jax.grad(lambda a: inverse_problem_objective(a, sigma, noisy_measurements)))(alpha_final)
sigma_alpha = 1/jnp.sqrt(hessian)
print(sigma_alpha)
print(f"Is alpha estimate within 2 standard deviations of actual? Answer: { 'Yes' if jnp.abs(alpha_final - alpha_true) <= 2*sigma_alpha else 'No'}")


####### PART 4 #######
# Compute the sensitivity at my fitted diffusivity
sensitivity_field = jax.jacfwd(forward_simulation, argnums=1)
evaluated_sensitivity_field = sensitivity_field(T0, alpha_final, h, dt, N)[-1]
expected_fischer_info = evaluated_sensitivity_field**2 / sigma**2

sigma_new = 1.0 / jnp.sqrt(hessian + expected_fischer_info)

best_new_measurement_indices = jnp.unravel_index(jnp.argmin(sigma_new), sigma_new.shape)
best_new_measurement_coordinates = (X[*best_new_measurement_indices], Y[*best_new_measurement_indices])
expected_new_standard_deviation = sigma_new[*best_new_measurement_indices]
expected_uncertainty_with_one_more_measurement_at_old_location = sigma_new[16,16]

print(f"best_new_measurement_indices: {best_new_measurement_indices}")
print(f"best_new_measurement_coordinates: {best_new_measurement_coordinates}")
print(f"expected_new_standard_deviation: {expected_new_standard_deviation}")
print(f"expected_uncertainty_with_one_more_measurement_at_old_location: {expected_uncertainty_with_one_more_measurement_at_old_location}")
print(f"percent reduction in uncertainty: {100*(1 - expected_new_standard_deviation/sigma_alpha)}%")

import plotly.express as px


# for_sim = forward_simulation(T0, alpha_nominal, h, dt, N)
# for i in range(N):
#     if i % N == -1:
#         fig = px.imshow(for_sim[i])
#         fig.show()