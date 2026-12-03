# jax-physics

This repo is a project I developed to further develop my skills with JAX by studying a demo I saw at a science museum: the surprising physical behavior of a ball rolling on a spinning turntable. I was fascinated that rather than immediately being flung off of the turntable, the ball moves in a circular orbit, but slowly spirals outward until it completely shoots away. While playing with the physical model at the museum, I became obsessed with the idea of trying to modulate the speed of the turntable such that the ball remains controlled for as long as possible. So I used my hands as turntable brakes and began developing an intuition through trial and error for what -- if anything -- I could do to tweak the wheel's speed and keep the ball under control.

After some time, I felt like I was getting the knack of it a bit, but I left the museum wanting to understand this physical system better, and wanting to solve it as a control problem. This was a perfect opportunity to write some JAX code and simulate the process myself, and then use automatic differentiation and an optimization routine (Adam) to optimize control parameters using reverse-mode differentiation. This project taught me a few things: not only is it possible to keep the ball from spiraling outward, and recover the ball once it starts oscillating, but the radial position of the ball can also be controlled by judicious choice of the turntable speed.

## Turntable simulation

The model follows a uniform solid sphere on a horizontal turntable.
Friction at the contact point changes both the ball's velocity and its spin.
All positions and velocities are measured in the fixed lab frame.

The main assumptions are:

- The ball and turntable are rigid, with contact at a single point.
- The ball stays on a horizontal surface, so the normal force is $N = mg$.
Bouncing and vertical motion are not modeled.
- The turntable's angular velocity is prescribed, and serves as the (continuous) parameter to be optimized.
- I experimented with viscous air drag, and Coulombic friction laws.
- Outside the turntable radius, the ball encounters a stationary (non-rotating) surface  
with the same friction law, rather than falling off an edge.

For a ball of mass $m$ and radius $R$, the moment of inertia about any
axis through its center is

$$
I = \frac{2}{5}mR^2.
$$

### Contact and friction

The ball can slip as well as roll. Its contact-point velocity depends
on both its linear velocity $\mathbf{v}$ and angular velocity
$\boldsymbol{\omega}$:

$$
\mathbf{v}_{\mathrm{ball}}
= \mathbf{v} + \boldsymbol{\omega} \times (-R\hat{\mathbf{z}}).
$$

At a point $\mathbf{r} = (x,y,0)$ on the turntable, the surface velocity is

$$
\mathbf{v}_{\mathrm{table}}
= \Omega(t)\hat{\mathbf{z}} \times \mathbf{r}.
$$

Friction acts to reduce the difference between these velocities. Define
$\mathbf{u} = \mathbf{v}_{\mathrm{table}}-\mathbf{v}_{\mathrm{ball}}$  
and $s = \mathbf{u}_2$. The implemented force law is inspired by traditional Coulombic friction:  static friction is modeled by introducing a large power-law velocity-mismatch force term at the contact point, up until a threshold velocity, at which point the friction force drops to constant kinetic friction.

$$
\mathbf{F}_f =
\begin{cases}
\mathbf{0}, & s = 0,\\
\mu_s mg \left(\dfrac{s}{s_0}\right)^p \dfrac{\mathbf{u}}{s},
& 0 < s \leq s_0,\\
\mu_k mg \dfrac{\mathbf{u}}{s}, & s > s_0.
\end{cases}
$$

Here $s_0$ sets the low-speed transition and $p$ controls the shape of
the ramp. This approximates friction near rest; it does not enforce
an exact no-slip constraint.

### Equations of motion

The same friction force accelerates the ball and produces a torque
about its center:

$$
m\dot{\mathbf{v}} = \mathbf{F}_f,
\qquad
I\dot{\boldsymbol{\omega}}
= (-R\hat{\mathbf{z}}) \times \mathbf{F}_f,
\qquad
\dot{\mathbf{x}} = \mathbf{v}.
$$

For now, the simulation uses simple forward Euler integration. Orientation is tracked  
with a quaternion, which is normalized after each step. Orientation is only integrated for visualization purposes, as the ball's moment of inertia is isotropic, so orientation is a cyclic (ignorable) coordinate of the the equations of motion.

## Controlling the rotation

To control the rotation, I approached it as an open-loop control problem. Provide a target position of the ball as a function of time, define a loss function (simple L2 loss between ball's position and target position). After exploring the physics, it became clear that the ball's position behaved a bit like a particle in a magnetic field: it tended to have a fast gyrokinetic "orbiting motion", following a guiding gyrocenter motion that can move gradually. I considered building a control basis using a piecewise-linear driver, but I ended up opting for a linearly ramping function plus a half-range Fourier sine basis to enable a family of continuous functions starting and ending at different values (linear function term introduced to avoid Gibbs phenomenon).

$$
\Omega(t)
= \Omega_{\mathrm{start}}
+ \left(\Omega_{\mathrm{end}}-\Omega_{\mathrm{start}}\right)\frac{\tau}{T}
+ \sum_{k=1}^{K} b_k \sin\left(\frac{k\pi\tau}{T}\right),
\qquad 0 \leq \tau \leq T,
$$

$$
\tau = t-t_{\mathrm{start}},
\qquad T = t_{\mathrm{end}}-t_{\mathrm{start}}.
$$

## Running it

```bash
uv sync
uv run pytest
```

`uv` reads `.python-version` and will fetch Python 3.13 if you don't have it.

```bash
uv run --with jax2onnx --with onnx --with onnxruntime python viewer/export_model.py
cd viewer/frontend && npm install && npm run dev
```

Then open <http://localhost:5173> to view the turntable simulation.

## Results

The optimizer is able to compute control parameters to move the ball from one radius to any other radius, at least away from the origin. It is also able to recover control of the ball even once the ball has already started losing control by adding just the right bump to kick it back to where it needs to be. The optimizer obtains solutions that converge excellently to the target position of the ball, however, only radial control is demonstrated, not circumferential control (along theta).  
  
The linear ramp of the controled turntable speed turns out to be instrumental for controling the radial position of the ball: gradually increasing the turntable's speed tends to move the ball toward the origin, while reducing it moves it outwards. This characterizes the gyrocenter motion of the ball, but oscillations about the gyrocenter still need to be tamed by introducing control excursions from a pure ramp function. Inspecting the computed Fourier coefficients makes this evident.   
  
Qualitatively, a rapid increase in turntable speed causes the ball's center to immediately move in the direction of the table's spin (the ball's spin can't keep up), and conversely a rapid decrease causes the ball to move in the opposite direction of the table's spin (the ball is rolling faster than the table spins beneath it, so it rolls backwards a bit). The physics works out such that the axis along these two directions behaves analogous to a momentum conjugate to the radial variable, so the sign of the theta-displacement of the ball acts to determine whether the ball will move inwards or outwards. Putting the conceptual pieces together, the qualitative picture for control turns out to be to control radius by controling theta to be appropriately signed to drive the ball in the radial direction you want, and control theta by either increasing or decreasing the speed of the turntable to cause the ball's existing angular velocity to either make the ball fall behind or roll ahead.

## Limitations and next steps

So far I have only demonstrated open loop control, but next I'd like to explore introducing a control system as a dynamic element in the simulation itself, with trainable parameters to learn a dynamic control strategy (as a function of the physical state variable) so that the model could be implemented on real hardware. What I've demonstrated here is an offiline training loop that solves a particular scenario subject to specific initial conditions and parameters, but the dynamic control approach would enable an online optimizer to run on a physical system with a control policy learned offline, which could be used as an initial policy for RL. 
