import scipy
import numpy as np

import  jax
import jax.numpy as jnp
from functools import partial
from jax import jit, random, vmap, lax
from .bernstein_coeff import bernstein_coeff_order10_new
	

class QPOptimizerEqx():
	def __init__(self, num_agent, t_fin=15, num=100, a_agent=0.4, b_agent=0.8):

		self.num_agent = num_agent
		self.num_con = int(scipy.special.binom(self.num_agent,2))

		self.num = num
		self.t_fin = t_fin
		self.num_circles, self.num_obs = 3, 6

		tot_time = np.linspace(0, self.t_fin, self.num)
		self.tot_time = tot_time
		tot_time_copy = tot_time.reshape(self.num, 1)

		# P Matrices
		self.P, self.Pdot, self.Pddot = bernstein_coeff_order10_new(10, tot_time_copy[0], tot_time_copy[-1], tot_time_copy)
		self.P_jax, self.Pdot_jax, self.Pddot_jax = jnp.asarray(self.P), jnp.asarray(self.Pdot), jnp.asarray(self.Pddot)

		# No. of Variables per agent
		self.nvar = jnp.shape(self.P_jax)[1]
		self.A_projection  = jnp.eye(self.nvar*self.num_agent)

		self.a_agent = a_agent
		self.b_agent = b_agent

		self.rho_agent = 1.0
		self.weight_smoothness = 1

		Q = self.get_Q()
		self.Q = Q

		A_fc = self.get_A_fc()
		self.A_fc = A_fc
		
		A_eq = self.get_A_eq()
		self.A_eq = A_eq
		
		A_eq_init = self.get_A_eq_init()
		self.A_eq_init = A_eq_init
		
		Q_tilda_inv_init = self.get_Q_tilde_inv_init(A_eq_init, Q)
		self.Q_tilda_inv_init = Q_tilda_inv_init
  
		Q_tilda_inv = self.get_Q_tilde_inv(A_fc, A_eq, Q)
		self.Q_tilda_inv = Q_tilda_inv

	def get_Q(self):

		# smoothness cost of all agents stacked up
		# Same as block diagonal actually without the extra multiplication
		Q = jnp.kron(jnp.eye(self.num_agent), jnp.dot(self.Pddot_jax.T, self.Pddot_jax)) 
		return Q
	
	def get_A_fc(self):
		def get_A_r(i):
			tmp = jnp.hstack((jnp.zeros((i, self.num_agent-i)), - jnp.eye(i)) )
			tmp = tmp.at[:,self.num_agent-i-1].set(1)
			return tmp

		tmp = jnp.vstack([get_A_r(i) for i in jnp.arange(self.num_agent-1, 0, -1)])

		return jnp.kron(tmp, self.P)

	def get_A_eq(self):
		return jnp.kron(
			jnp.eye(self.num_agent), 
			jnp.vstack([self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1]])
		)

	def get_Q_tilde_inv(self, A_fc, A_eq, Q):
		return jnp.linalg.inv(
			jnp.vstack([
				jnp.hstack([self.weight_smoothness*Q + self.rho_agent*jnp.dot(A_fc.T, A_fc), A_eq.T]), 
				jnp.hstack([A_eq, jnp.zeros((A_eq.shape[0], A_eq.shape[0]))])
			])
		)	
	
	def get_Q_tilde_inv_init(self, A_eq_init, Q):
		return jnp.linalg.inv(
			jnp.vstack([
				jnp.hstack([jnp.dot(self.A_projection.T, self.A_projection) , A_eq_init.T]), 
				jnp.hstack([A_eq_init, jnp.zeros((A_eq_init.shape[0], A_eq_init.shape[0]))])
			])
		)	
 
	def get_A_eq_init(self):
		# TODO(why is this the same as A_eq)
		return jnp.kron(
			jnp.eye(self.num_agent), 
			jnp.vstack([self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1]])
		)

	def qp_layer_init(self, b_eq_init, c_pred):

		lincost = - c_pred @ self.A_projection
		sol = jnp.concat([-lincost, b_eq_init], axis=-1) @ self.Q_tilda_inv_init
		primal_sol = sol[:, :self.nvar*self.num_agent]

		return primal_sol
	
	def __call__(self, c_pred, state):
		
		b_eq_init = jax.lax.collapse(state, start_dimension=-2)
		primal_sol = self.qp_layer_init(b_eq_init, c_pred)
		return primal_sol
		

def nudge(x, epsilon=1e-5):
	offset = (x == 0) * epsilon
	return x + offset


class ProjectionObs:
	def __init__(self, num_agent, num_obs, ra_obs, rb_obs):

		self.num_agent = num_agent
		self.num_obs = num_obs
		self.num_con = int(scipy.special.binom(self.num_agent,2))
		self.a_agent = 0.40 # crazy fly dimensions
		self.b_agent = 0.80
		
		self.a_obs = ra_obs+(self.a_agent/2.0) 
		self.b_obs = rb_obs+(self.b_agent/2.0)
		# self.c_obs

		self.t_fin = 5
		self.num = 50

		self.t = self.t_fin/self.num
		
		tot_time = np.linspace(0, self.t_fin, self.num)
		self.tot_time = tot_time
		tot_time_copy = tot_time.reshape(self.num, 1)
		
		self.P, self.Pdot, self.Pddot = bernstein_coeff_order10_new(10, tot_time_copy[0], tot_time_copy[-1], tot_time_copy)
		self.P_jax, self.Pdot_jax, self.Pddot_jax = jnp.asarray(self.P), jnp.asarray(self.Pdot), jnp.asarray(self.Pddot)
		self.nvar = jnp.shape(self.P_jax)[1]

		###################### parameters

		self.rho_agent = 1.0
		self.rho_ineq = 1.0
		self.rho_bounds = 1
		self.rho_ell = 1.0
		self.rho_obs = 1.0
		self.rho_projection = 1.00
		self.weight_smoothness = 10
		
		self.v_max = 3.0
		self.v_min = 0.01

		self.a_max = 5.0
  
		# self.wheel_base = 2.5
		# self.num_mean_update = 4
  
		#################################################
		self.maxiter = 200

		######## computing all the necessary matrices

		self.A_projection  = np.eye(self.nvar*self.num_agent)

		A_bounds, A_bounds_single_agent = self.get_A_bounds()
  
		self.A_bounds = A_bounds
		self.A_bounds_single_agent = A_bounds_single_agent
  		
		Q_x = self.get_Q_x()
		self.Q_x = jnp.asarray(Q_x)
  
		Q_y = self.get_Q_y()
		self.Q_y = jnp.asarray(Q_y)
  
		A_fc = self.get_A_fc()
		self.A_fc = jnp.asarray(A_fc)

		A_obs = self.get_A_obs()
		self.A_obs = A_obs

		A_v = self.get_A_v()
		self.A_v = jnp.asarray(A_v)

		A_p = self.get_A_p()
		self.A_p = A_p
  
		A_a = self.get_A_a()
		self.A_a = jnp.asarray(A_a)
		
		A_eq_x = self.get_A_eq_x()
		self.A_eq_x = jnp.asarray(A_eq_x)
  
		A_eq_y = self.get_A_eq_y()
		self.A_eq_y = jnp.asarray(A_eq_y)
  
		self.Q_tilda_inv_x, self.Q_tilda_inv_y = self.get_Q_tilde_inv(Q_x, Q_y, A_fc, A_eq_x, A_eq_y)
		self.Q_tilda_inv_init_x, self.Q_tilda_inv_init_y = self.get_Q_tilde_inv_init(Q_x, Q_y, A_fc, A_eq_x, A_eq_y)

		self.epsilon = 0.000001

	def get_A_bounds(self):
		A_bounds_single_agent = np.vstack(( self.P, -self.P    ))
		return np.kron(np.identity(self.num_agent), A_bounds_single_agent ), A_bounds_single_agent

	def get_A_v(self):
		return np.kron(np.identity(self.num_agent), self.Pdot )
	
	def get_A_p(self):
		return np.kron(np.identity(self.num_agent), self.P )

	def get_A_a(self):
		return np.kron(np.identity(self.num_agent), self.Pddot )
	
	def get_A_obs(self):
		return np.kron(np.identity(self.num_agent), np.tile(self.P, (self.num_obs, 1)  )   )

	def get_Q_x(self):
		Q = np.kron(np.identity(self.num_agent), self.weight_smoothness*np.dot(self.Pddot.T, self.Pddot)) ################### smoothness cost and desired velocity cost of all agents stacked up
		return Q

	def get_Q_y(self):
		Q = np.kron(np.identity(self.num_agent), self.weight_smoothness*np.dot(self.Pddot.T, self.Pddot)) ################### smoothness cost and lane merging cost of all agents stacked up
		return Q

	def get_A_fc(self):
		def get_A_r(i):
			tmp = np.hstack((np.zeros((i, self.num_agent-i)), -np.identity(i)))
			tmp[:,self.num_agent-i-1]=1
			return tmp
		
		tmp = np.vstack([get_A_r(i) for i in np.arange(self.num_agent-1, 0, -1)])
		return np.kron(tmp, self.P)

	def get_A_eq_x(self):
		return np.kron(np.identity(self.num_agent), np.vstack((self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1]  )))

	def get_A_eq_y(self):
		return np.kron(np.identity(self.num_agent), np.vstack((self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1]  )))

	def get_Q_tilde_inv(self, Q_x, Q_y, A_fc, A_eq_x, A_eq_y):
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( self.rho_projection*jnp.dot(self.A_projection.T, self.A_projection)+self.rho_agent*jnp.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds)+self.rho_obs*jnp.dot(self.A_obs.T, self.A_obs), A_eq_x.T)), 
									 np.hstack((A_eq_x, np.zeros((np.shape(A_eq_x)[0], np.shape(A_eq_x)[0])))))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( self.rho_projection*jnp.dot(self.A_projection.T, self.A_projection)+self.rho_agent*jnp.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds)+self.rho_obs*jnp.dot(self.A_obs.T, self.A_obs), A_eq_y.T)), 
									 np.hstack((A_eq_y, np.zeros((np.shape(A_eq_y)[0], np.shape(A_eq_y)[0])))))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y
	
	def get_Q_tilde_inv_init(self, Q_x, Q_y, A_fc, A_eq_x, A_eq_y):
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( self.A_projection, A_eq_x.T)), 
									 np.hstack((A_eq_x, np.zeros((np.shape(A_eq_x)[0], np.shape(A_eq_x)[0])))))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( self.A_projection, A_eq_y.T)), 
									 np.hstack((A_eq_x, np.zeros((np.shape(A_eq_x)[0], np.shape(A_eq_x)[0])))))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y

	def compute_obs_trajectories(self, x_obs, y_obs, vx_obs, vy_obs):

		x_obs_traj = (x_obs + vx_obs * self.tot_time[:, jnp.newaxis]).T # num_obs x num
		y_obs_traj = (y_obs + vy_obs * self.tot_time[:, jnp.newaxis]).T
		
		x_obs_traj = x_obs_traj.reshape(self.num_obs*self.num)
		y_obs_traj = y_obs_traj.reshape(self.num_obs*self.num)

		x_obs_traj_joint = jnp.tile(x_obs_traj, (self.num_agent))
		y_obs_traj_joint = jnp.tile(y_obs_traj, (self.num_agent))

		return x_obs_traj_joint, y_obs_traj_joint

	def compute_boundary_vec_single(self, state_x, state_y):
	
		b_eq_x = state_x.reshape(6, self.num_agent).T 
		b_eq_y = state_y.reshape(6, self.num_agent).T 

		b_eq_x = b_eq_x.reshape(self.num_agent*6)
		b_eq_y = b_eq_y.reshape(self.num_agent*6)

		return b_eq_x, b_eq_y
	
	def qp_layer_init(self, b_eq_x_init, b_eq_y_init, c_x_guess, c_y_guess):

		lincost_x = - jnp.dot(self.A_projection.T, c_x_guess)
		lincost_y = - jnp.dot(self.A_projection.T, c_y_guess)
					
		sol_x = jnp.dot(self.Q_tilda_inv_init_x, jnp.hstack([-lincost_x, b_eq_x_init]))
		sol_y = jnp.dot(self.Q_tilda_inv_init_y, jnp.hstack([-lincost_y, b_eq_y_init]))
		
		primal_sol_x = sol_x[0:self.nvar*self.num_agent]
		primal_sol_y = sol_y[0:self.nvar*self.num_agent]

		return primal_sol_x, primal_sol_y

	def compute_x(self, d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs, c_x_pred, c_y_pred):

		b_agent_x = self.a_agent*d_agent*jnp.cos(alpha_agent)
		b_agent_y = self.a_agent*d_agent*jnp.sin(alpha_agent)

		b_obs_x = x_obs_traj_joint+self.a_obs*d_obs*jnp.cos(alpha_obs)
		b_obs_y = y_obs_traj_joint+self.a_obs*d_obs*jnp.sin(alpha_obs)
		
		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num)),  -x_min*jnp.ones((self.num))))
		x_max_vec = jnp.tile(x_max_temp, (self.num_agent))

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num)),  -y_min*jnp.ones((self.num))))
		y_max_vec = jnp.tile(y_max_temp, (self.num_agent))

		b_bounds_x = x_max_vec
		b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		b_bounds_y_aug = b_bounds_y-s_bounds_y
  
		lincost_x = -lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_x)-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_x_aug)-self.rho_obs*jnp.dot(self.A_obs.T, b_obs_x)-self.rho_projection*jnp.dot(self.A_projection.T, c_x_pred)
		lincost_y = -lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_y)-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_y_aug)-self.rho_obs*jnp.dot(self.A_obs.T, b_obs_y)-self.rho_projection*jnp.dot(self.A_projection.T, c_y_pred)
  	
		sol_x = jnp.dot(self.Q_tilda_inv_x, jnp.hstack(( -lincost_x, b_eq_x )))
		sol_y = jnp.dot(self.Q_tilda_inv_y, jnp.hstack(( -lincost_y, b_eq_y )))
  
		################## from here
		primal_sol_x = sol_x[0:self.num_agent*self.nvar]
		primal_sol_y = sol_y[0:self.num_agent*self.nvar]
  
		return primal_sol_x, primal_sol_y

	def compute_alpha_d(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_obs_traj_joint, y_obs_traj_joint, x_min, x_max, y_min, y_max):
	 
		wc_alpha_agent = jnp.dot(self.A_fc, primal_sol_x)
		ws_alpha_agent = jnp.dot(self.A_fc, primal_sol_y)

		alpha_agent = jnp.arctan2(ws_alpha_agent, nudge(wc_alpha_agent))
  
		r_agent = jnp.sqrt((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+self.epsilon )

		d_agent_temp = r_agent
  
		d_agent = jnp.maximum(jnp.ones((self.num_con*(self.num))), d_agent_temp )
  
		x_extend = jnp.dot(self.A_obs, primal_sol_x) 
		y_extend = jnp.dot(self.A_obs, primal_sol_y)

		wc_alpha_obs = (x_extend - x_obs_traj_joint)
		ws_alpha_obs = (y_extend - y_obs_traj_joint)

		wc_alpha = wc_alpha_obs.reshape(self.num * self.num_obs*self.num_agent)
		ws_alpha = ws_alpha_obs.reshape(self.num * self.num_obs*self.num_agent)

		alpha_obs = jnp.arctan2(ws_alpha_obs, nudge(wc_alpha_obs) )
		r_obs = jnp.sqrt((wc_alpha_obs**2/self.a_obs**2)+(ws_alpha_obs**2/self.a_obs**2)+self.epsilon )
  
		d_temp = r_obs
		d_obs = jnp.maximum(jnp.ones((self.num * self.num_obs*self.num_agent)), d_temp)
  
		res_x_obs_vec = wc_alpha - self.a_obs * d_obs * jnp.cos(alpha_obs)
		res_y_obs_vec = ws_alpha - self.a_obs * d_obs * jnp.sin(alpha_obs)
	
		res_x_agent = wc_alpha_agent-(self.a_agent)*d_agent*jnp.cos(alpha_agent)
		res_y_agent = ws_alpha_agent-(self.a_agent)*d_agent*jnp.sin(alpha_agent)

		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num  )),  -x_min*jnp.ones((self.num  ))))
		x_max_vec = jnp.tile(x_max_temp, (self.num_agent)  )

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num  )),  -y_min*jnp.ones((self.num  ))))
		y_max_vec = jnp.tile(y_max_temp, (self.num_agent)  )

		b_bounds_x = x_max_vec
		# b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		# b_bounds_y_aug = b_bounds_y-s_bounds_y

		s_bounds_x = jnp.maximum( jnp.zeros(( 2*self.num*self.num_agent )), - jnp.dot(self.A_bounds, primal_sol_x)+b_bounds_x  )
		s_bounds_y = jnp.maximum( jnp.zeros(( 2*self.num*self.num_agent )), - jnp.dot(self.A_bounds, primal_sol_y)+b_bounds_y  )

		res_bounds_x = jnp.dot(self.A_bounds, primal_sol_x)-b_bounds_x+s_bounds_x
		res_bounds_y = jnp.dot(self.A_bounds, primal_sol_y)-b_bounds_y+s_bounds_y	
	
		lamda_x = lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, res_x_agent)-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_x)-self.rho_obs*jnp.dot(self.A_obs.T, res_x_obs_vec)
		lamda_y = lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, res_y_agent)-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_y)-self.rho_obs*jnp.dot(self.A_obs.T, res_y_obs_vec)
			
		primal_residual = jnp.linalg.norm(res_x_agent, axis=0)+jnp.linalg.norm(res_y_agent, axis=0)\
  						 +jnp.linalg.norm(res_bounds_x, axis=0)+jnp.linalg.norm(res_bounds_y, axis=0)\
						 +jnp.linalg.norm(res_x_obs_vec, axis=0)+jnp.linalg.norm(res_y_obs_vec, axis=0)
		
		# primal_residual = jnp.sum(jnp.abs(res_x_agent))+jnp.sum(jnp.abs(res_y_agent))\
  		# 				 +jnp.sum(jnp.abs(res_bounds_x))+jnp.sum(jnp.abs(res_bounds_y))\
		# 				 +jnp.sum(jnp.abs(res_x_obs_vec))+jnp.sum(jnp.abs(res_y_obs_vec))

		return alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs, s_bounds_x, s_bounds_y
	
	def custom_forward(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, state_x, state_y, x_min, x_max, y_min, y_max, x_obs, y_obs, vx_obs, vy_obs, c_x_pred, c_y_pred):
	
		b_eq_x, b_eq_y = self.compute_boundary_vec_single(state_x, state_y)
		x_obs_traj_joint, y_obs_traj_joint = self.compute_obs_trajectories(x_obs, y_obs, vx_obs, vy_obs)

		def lax_solve(carry, idx):
	  
			primal_sol_x, primal_sol_y, lamda_x, lamda_y  = carry	

			primal_sol_x_prev = primal_sol_x  
			primal_sol_y_prev = primal_sol_y 
   
			lamda_x_prev = lamda_x 
			lamda_y_prev = lamda_y 
	  
			alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs, s_bounds_x, s_bounds_y = self.compute_alpha_d(primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_obs_traj_joint, y_obs_traj_joint, x_min, x_max, y_min, y_max)
			primal_sol_x, primal_sol_y = self.compute_x(d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs, c_x_pred, c_y_pred)
	 
			dual_residual = jnp.linalg.norm( primal_sol_x_prev-primal_sol_x, axis=0) + jnp.linalg.norm( primal_sol_y_prev-primal_sol_y, axis=0)\
						   + jnp.linalg.norm(lamda_x_prev-lamda_x, axis=0) + jnp.linalg.norm(lamda_y_prev-lamda_y, axis=0)

			return (primal_sol_x, primal_sol_y, lamda_x, lamda_y), (primal_residual, dual_residual)
		 
		carry_init = (primal_sol_x, primal_sol_y, lamda_x, lamda_y)
		carry_final, res_tot = lax.scan(lax_solve, carry_init, jnp.arange(self.maxiter))

		primal_sol_x, primal_sol_y, lamda_x, lamda_y = carry_final 
		res_primal, res_fixed_point = res_tot

		res_primal_stack = jnp.stack(res_primal )
		res_fixed_point_stack = jnp.stack(res_fixed_point )

		accumulated_res_primal = jnp.sum(res_primal_stack, axis = 0)/self.maxiter
		accumulated_res_fixed_point = jnp.sum(res_fixed_point_stack, axis = 0)/self.maxiter	

		return primal_sol_x, primal_sol_y, res_primal, res_fixed_point, lamda_x, lamda_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack
	


class learned_multi_agent_optim():

	def __init__(self, num_agent, t_fin=5, num=50, a_agent=0.4, b_agent=0.8):

		self.num_agent = num_agent
		self.num_con = int(scipy.special.binom(self.num_agent,2))
		self.a_agent = a_agent
		self.b_agent = b_agent

		self.t_fin = t_fin
		self.num = num

		self.t = self.t_fin/self.num
		
		tot_time = np.linspace(0, self.t_fin, self.num)
		tot_time_copy = tot_time.reshape(self.num, 1)
		
		self.P, self.Pdot, self.Pddot = bernstein_coeff_order10_new(10, tot_time_copy[0], tot_time_copy[-1], tot_time_copy)
		self.P_jax, self.Pdot_jax, self.Pddot_jax = jnp.asarray(self.P), jnp.asarray(self.Pdot), jnp.asarray(self.Pddot)

		self.nvar = jnp.shape(self.P_jax)[1]

		self.rho_agent = 1.0
		self.rho_ineq = 1.0
		self.rho_bounds = 1
		self.rho_ell = 1.0
		self.weight_smoothness = 20
		
		self.v_max = 3.0
		self.v_min = 0.01

		self.a_max = 5.0
  
		# self.wheel_base = 2.5
		# self.num_mean_update = 4
  
		#################################################

		######## computing all the necessary matrices
  

		A_bounds, A_bounds_single_agent = self.get_A_bounds()
  
		self.A_bounds = A_bounds
		self.A_bounds_single_agent = A_bounds_single_agent
  		
		Q_x = self.get_Q_x()
		self.Q_x = jnp.asarray(Q_x)
  
		Q_y = self.get_Q_y()
		self.Q_y = jnp.asarray(Q_y)
  
		Q_z = self.get_Q_z()
		self.Q_z = jnp.asarray(Q_z)
  	 	
		A_fc = self.get_A_fc()
		self.A_fc = jnp.asarray(A_fc)

		
		A_v = self.get_A_v()
		self.A_v = jnp.asarray(A_v)
  
		A_a = self.get_A_a()
		self.A_a = jnp.asarray(A_a)
		
		A_eq_x = self.get_A_eq_x()
		self.A_eq_x = jnp.asarray(A_eq_x)
  
		A_eq_y = self.get_A_eq_y()
		self.A_eq_y = jnp.asarray(A_eq_y)
  
		A_eq_z = self.get_A_eq_y()
		self.A_eq_z = jnp.asarray(A_eq_z)
  
		self.Q_tilda_inv_x, self.Q_tilda_inv_y, self.Q_tilda_inv_z = self.get_Q_tilde_inv(Q_x, Q_y, Q_z, A_fc, A_eq_x, A_eq_y, A_eq_z)

		self.epsilon = 0.000001

	def get_A_bounds(self):
	 
		A_bounds_single_agent = np.vstack(( self.P, -self.P    ))

		return np.kron(np.identity(self.num_agent), A_bounds_single_agent ), A_bounds_single_agent
 

	def get_A_v(self):

		return np.kron(np.identity(self.num_agent), self.Pdot )

	def get_A_a(self):

		return np.kron(np.identity(self.num_agent), self.Pddot )
	
  
	def get_Q_x(self):

		Q = np.kron(np.identity(self.num_agent), self.weight_smoothness*np.dot(self.Pddot.T, self.Pddot)      ) ################### smoothness cost and desired velocity cost of all agents stacked up

		return Q


	def get_Q_y(self):

		Q = np.kron(np.identity(self.num_agent), self.weight_smoothness*np.dot(self.Pddot.T, self.Pddot)      ) ################### smoothness cost and lane merging cost of all agents stacked up

		return Q


	def get_Q_z(self):

		Q = np.kron(np.identity(self.num_agent), self.weight_smoothness*np.dot(self.Pddot.T, self.Pddot)      ) ################### smoothness cost and lane merging cost of all agents stacked up

		return Q

	
	def get_A_fc(self):

		def get_A_r(i):
			tmp = np.hstack((np.zeros((i, self.num_agent-i)), -np.identity(i)))
			tmp[:,self.num_agent-i-1]=1
			return tmp

		tmp = np.vstack([get_A_r(i) for i in np.arange(self.num_agent-1, 0, -1)])

		return np.kron(tmp, self.P)


	def get_A_eq_x(self):

		return np.kron(np.identity(self.num_agent), np.vstack((self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1]  )))


	def get_A_eq_y(self):

		return np.kron(np.identity(self.num_agent), np.vstack((self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1]  )))


	def get_A_eq_z(self):

		return np.kron(np.identity(self.num_agent), np.vstack((self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1]  )))


	def get_Q_tilde_inv(self, Q_x, Q_y, Q_z, A_fc, A_eq_x, A_eq_y, A_eq_z):
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( Q_x + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds), A_eq_x.T)  ), 
									 np.hstack((A_eq_x, np.zeros((np.shape(A_eq_x)[0], np.shape(A_eq_x)[0])))))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( Q_y + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds), A_eq_y.T)), 
									 np.hstack((A_eq_y, np.zeros((np.shape(A_eq_y)[0], np.shape(A_eq_y)[0])))))))	
  
		Q_tilda_inv_z = np.linalg.inv(np.vstack((np.hstack(( Q_z + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds), A_eq_z.T)), 
									 np.hstack((A_eq_z, np.zeros((np.shape(A_eq_z)[0], np.shape(A_eq_z)[0])))))))
  	
		return Q_tilda_inv_x, Q_tilda_inv_y, Q_tilda_inv_z
	

	def compute_x(self, d_agent, alpha_agent, beta_agent, lamda_x, lamda_y, lamda_z, b_eq_x, b_eq_y, b_eq_z, x_max, x_min, y_max, y_min, z_min, z_max, s_bounds_x, s_bounds_y, s_bounds_z):

		b_agent_x = self.a_agent*d_agent*jnp.cos(alpha_agent)*jnp.sin(beta_agent)
		b_agent_y = self.a_agent*d_agent*jnp.sin(alpha_agent)*jnp.sin(beta_agent)
		b_agent_z = self.b_agent*d_agent*jnp.cos(beta_agent)
		
		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num  )),  -x_min*jnp.ones((self.num  ))       ))
		x_max_vec = jnp.tile(x_max_temp, (self.num_agent)  )

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num  )),  -y_min*jnp.ones((self.num  ))       ))
		y_max_vec = jnp.tile(y_max_temp, (self.num_agent)  )

		z_max_temp = jnp.hstack(( z_max*jnp.ones((self.num  )),  -z_min*jnp.ones((self.num  ))       ))
		z_max_vec = jnp.tile(z_max_temp, (self.num_agent)  )

		
		b_bounds_x = x_max_vec
		b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		b_bounds_y_aug = b_bounds_y-s_bounds_y
  
		b_bounds_z = z_max_vec
		b_bounds_z_aug = b_bounds_z-s_bounds_z
 	
		lincost_x = -lamda_x - self.rho_agent * jnp.dot(self.A_fc.T, b_agent_x) - self.rho_bounds * jnp.dot(self.A_bounds.T, b_bounds_x_aug)
		lincost_y = -lamda_y - self.rho_agent * jnp.dot(self.A_fc.T, b_agent_y) - self.rho_bounds * jnp.dot(self.A_bounds.T, b_bounds_y_aug)
		lincost_z = -lamda_z - self.rho_agent * jnp.dot(self.A_fc.T, b_agent_z) - self.rho_bounds * jnp.dot(self.A_bounds.T, b_bounds_z_aug)
  	
		sol_x = jnp.dot(self.Q_tilda_inv_x, jnp.hstack(( -lincost_x, b_eq_x )))
		sol_y = jnp.dot(self.Q_tilda_inv_y, jnp.hstack(( -lincost_y, b_eq_y )))
		sol_z = jnp.dot(self.Q_tilda_inv_z, jnp.hstack(( -lincost_z, b_eq_z )))
  

		################## from here
		primal_sol_x = sol_x[0:self.num_agent*self.nvar]
		primal_sol_y = sol_y[0:self.num_agent*self.nvar]
		primal_sol_z = sol_z[0:self.num_agent*self.nvar]
		
  
		s_bounds_x = jnp.maximum( jnp.zeros((2*self.num*self.num_agent,)), - jnp.dot(self.A_bounds, primal_sol_x) + b_bounds_x)
  
		s_bounds_y = jnp.maximum( jnp.zeros((2*self.num*self.num_agent,)), - jnp.dot(self.A_bounds, primal_sol_y) + b_bounds_y)
		s_bounds_z = jnp.maximum( jnp.zeros((2*self.num*self.num_agent,)), - jnp.dot(self.A_bounds, primal_sol_z) + b_bounds_z)
		

		res_bounds_x = jnp.dot(self.A_bounds, primal_sol_x) - b_bounds_x + s_bounds_x
		res_bounds_y = jnp.dot(self.A_bounds, primal_sol_y) - b_bounds_y + s_bounds_y	
		res_bounds_z = jnp.dot(self.A_bounds, primal_sol_z) - b_bounds_z + s_bounds_z	

 
		return primal_sol_x, primal_sol_y, primal_sol_z, s_bounds_x, s_bounds_y, s_bounds_z, res_bounds_x, res_bounds_y, res_bounds_z 

	def compute_alpha_d(self, primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z, res_bounds_x, res_bounds_y, res_bounds_z):
	 
		##############computing xi-xj

		wc_alpha_agent = jnp.dot(self.A_fc, primal_sol_x) ### xi-xj
  
		ws_alpha_agent = jnp.dot(self.A_fc, primal_sol_y) ### yi-yj
		alpha_agent = jnp.arctan2(ws_alpha_agent, wc_alpha_agent )
  
		wc_beta_agent = jnp.dot(self.A_fc, primal_sol_z) ### zi-zj

		r_agent = jnp.sqrt((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+(wc_beta_agent**2/self.b_agent**2)+self.epsilon )
		beta_agent = jnp.arccos(wc_beta_agent/(self.b_agent*r_agent))

		# c_1_d_agent = 1.0*self.a_agent**2*jnp.sin(beta_agent)**2 - 1.0*self.b_agent**2*jnp.sin(beta_agent)**2 + 1.0*self.b_agent**2
		# c_2_d_agent = 1.0*self.a_agent*wc_alpha_agent*jnp.sin(beta_agent)*jnp.cos(alpha_agent) + 1.0*self.a_agent*ws_alpha_agent*jnp.sin(alpha_agent)*jnp.sin(beta_agent) + 1.0*self.b_agent*wc_beta_agent*jnp.cos(beta_agent)

		# d_agent_temp = c_2_d_agent/c_1_d_agent
  
		d_agent_temp = r_agent
		d_agent = jnp.maximum(jnp.ones((self.num_con*(self.num) )), d_agent_temp)
	
		res_x_agent = wc_alpha_agent - (self.a_agent) * d_agent * jnp.cos(alpha_agent) * jnp.sin(beta_agent)
		res_y_agent = ws_alpha_agent - (self.a_agent) * d_agent * jnp.sin(alpha_agent) * jnp.sin(beta_agent)
		res_z_agent = wc_beta_agent - (self.b_agent) * d_agent * jnp.cos(beta_agent) 
 	
		lamda_x = lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, res_x_agent)-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_x)
		lamda_y = lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, res_y_agent)-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_y)
		lamda_z = lamda_z-self.rho_agent*jnp.dot(self.A_fc.T, res_z_agent)-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_z)
			
		primal_residual = jnp.linalg.norm(res_x_agent)+jnp.linalg.norm(res_y_agent)+jnp.linalg.norm(res_z_agent)\
  						 +jnp.linalg.norm(res_bounds_x)+jnp.linalg.norm(res_bounds_y)+jnp.linalg.norm(res_bounds_z)
       

		return alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, primal_residual
	
	def true_fun(self, carry, b_eq_x, b_eq_y, b_eq_z, x_max, x_min, y_max, y_min, z_min, z_max):
		primal_sol_x, primal_sol_y, primal_sol_z, alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, s_bounds_x, s_bounds_y, s_bounds_z  = carry	

		primal_sol_x_prev = primal_sol_x  
		primal_sol_y_prev = primal_sol_y 
		primal_sol_z_prev = primal_sol_z 

		lamda_x_prev = lamda_x 
		lamda_y_prev = lamda_y 
		lamda_z_prev = lamda_z 
	
	
		primal_sol_x, primal_sol_y, primal_sol_z, s_bounds_x, s_bounds_y, s_bounds_z, res_bounds_x, res_bounds_y, res_bounds_z   = self.compute_x(d_agent, alpha_agent, beta_agent, lamda_x, lamda_y, lamda_z, b_eq_x, b_eq_y, b_eq_z, x_max, x_min, y_max, y_min, z_min, z_max, s_bounds_x, s_bounds_y, s_bounds_z)

		alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, primal_residual = self.compute_alpha_d(primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z, res_bounds_x, res_bounds_y, res_bounds_z)
	
		res = primal_residual 

		dual_residual = jnp.linalg.norm( primal_sol_x_prev-primal_sol_x)+jnp.linalg.norm( primal_sol_y_prev-primal_sol_y)+jnp.linalg.norm( primal_sol_z_prev-primal_sol_z)\
						+jnp.linalg.norm(lamda_x_prev-lamda_x)+jnp.linalg.norm(lamda_y_prev-lamda_y)+jnp.linalg.norm(lamda_z_prev-lamda_z)
		
		return (primal_sol_x, primal_sol_y, primal_sol_z, alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, s_bounds_x, s_bounds_y, s_bounds_z ), (res, dual_residual)
	

	def false_fun(self, carry, b_eq_x, b_eq_y, b_eq_z, x_max, x_min, y_max, y_min, z_min, z_max):
		primal_sol_x, primal_sol_y, primal_sol_z, alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, s_bounds_x, s_bounds_y, s_bounds_z  = carry	

		res = jnp.nan 
		dual_residual = jnp.nan
		
		return (primal_sol_x, primal_sol_y, primal_sol_z, alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, s_bounds_x, s_bounds_y, s_bounds_z ), (res, dual_residual)

	def solve_2(self, context, fixed_point_state, maxiter, max_max_iter):
		state, x_min, x_max, y_min, y_max, z_min, z_max = context
		d_agent, alpha_agent, beta_agent, primal_x, primal_y, primal_z, lamda_x, lamda_y, lamda_z, s_bounds_x, s_bounds_y, s_bounds_z = fixed_point_state

		alpha_agent_init = alpha_agent 
		beta_agent_init = beta_agent 
		d_agent_init = d_agent  

		lamda_x_init = lamda_x 
		lamda_y_init = lamda_y  
		lamda_z_init = lamda_z  

		primal_sol_x_init = primal_x
		primal_sol_y_init = primal_y
		primal_sol_z_init = primal_z

		s_bounds_x_init = s_bounds_x 
		s_bounds_y_init = s_bounds_y 
		s_bounds_z_init = s_bounds_z
  
		b_eq_x, b_eq_y, b_eq_z = jax.lax.collapse(state, start_dimension=-2)

		def lax_solve(carry, idx):
			return jax.lax.cond(
				idx, self.true_fun, self.false_fun,
				carry, b_eq_x, b_eq_y, b_eq_z, x_max, x_min, y_max, y_min, z_min, z_max
			)
		
		carry_init = ( primal_sol_x_init, primal_sol_y_init, primal_sol_z_init, alpha_agent_init, beta_agent_init, d_agent_init, lamda_x_init, lamda_y_init, lamda_z_init, s_bounds_x_init, s_bounds_y_init, s_bounds_z_init  )
		carry_final, res_tot = jax.lax.scan(lax_solve, carry_init, jnp.arange(max_max_iter) <= maxiter)

		primal_sol_x, primal_sol_y, primal_sol_z, alpha_agent, beta_agent, d_agent, lamda_sol_x, lamda_sol_y, lamda_sol_z, s_bounds_x, s_bounds_y, s_bounds_z  = carry_final 
		res, dual_residual = res_tot

		return (d_agent, alpha_agent, beta_agent, primal_sol_x, primal_sol_y, primal_sol_z, lamda_sol_x, lamda_sol_y, lamda_sol_z, s_bounds_x, s_bounds_y, s_bounds_z), (res, dual_residual)


	def solve(self, context, fixed_point_state, maxiter):
		state, x_min, x_max, y_min, y_max, z_min, z_max = context
		d_agent, alpha_agent, beta_agent, primal_x, primal_y, primal_z, lamda_x, lamda_y, lamda_z, s_bounds_x, s_bounds_y, s_bounds_z = fixed_point_state

		alpha_agent_init = alpha_agent 
		beta_agent_init = beta_agent 
		d_agent_init = d_agent  

		lamda_x_init = lamda_x 
		lamda_y_init = lamda_y  
		lamda_z_init = lamda_z  

		primal_sol_x_init = primal_x
		primal_sol_y_init = primal_y
		primal_sol_z_init = primal_z

		s_bounds_x_init = s_bounds_x 
		s_bounds_y_init = s_bounds_y 
		s_bounds_z_init = s_bounds_z
  
		b_eq_x, b_eq_y, b_eq_z = jax.lax.collapse(state, start_dimension=-2)

		def lax_solve(carry, idx):

			primal_sol_x, primal_sol_y, primal_sol_z, alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, s_bounds_x, s_bounds_y, s_bounds_z  = carry	

			primal_sol_x_prev = primal_sol_x  
			primal_sol_y_prev = primal_sol_y 
			primal_sol_z_prev = primal_sol_z 
   
			lamda_x_prev = lamda_x 
			lamda_y_prev = lamda_y 
			lamda_z_prev = lamda_z 
	  
	  
			primal_sol_x, primal_sol_y, primal_sol_z, s_bounds_x, s_bounds_y, s_bounds_z, res_bounds_x, res_bounds_y, res_bounds_z   = self.compute_x(d_agent, alpha_agent, beta_agent, lamda_x, lamda_y, lamda_z, b_eq_x, b_eq_y, b_eq_z, x_max, x_min, y_max, y_min, z_min, z_max, s_bounds_x, s_bounds_y, s_bounds_z)

			alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, primal_residual = self.compute_alpha_d(primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z, res_bounds_x, res_bounds_y, res_bounds_z)
	 
			res = primal_residual 
   
			dual_residual = jnp.linalg.norm( primal_sol_x_prev-primal_sol_x)+jnp.linalg.norm( primal_sol_y_prev-primal_sol_y)+jnp.linalg.norm( primal_sol_z_prev-primal_sol_z)\
						   +jnp.linalg.norm(lamda_x_prev-lamda_x)+jnp.linalg.norm(lamda_y_prev-lamda_y)+jnp.linalg.norm(lamda_z_prev-lamda_z)
  

			return (primal_sol_x, primal_sol_y, primal_sol_z, alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, s_bounds_x, s_bounds_y, s_bounds_z ), (res, dual_residual)
		 
		
		carry_init = ( primal_sol_x_init, primal_sol_y_init, primal_sol_z_init, alpha_agent_init, beta_agent_init, d_agent_init, lamda_x_init, lamda_y_init, lamda_z_init, s_bounds_x_init, s_bounds_y_init, s_bounds_z_init  )
		carry_final, res_tot = jax.lax.scan(lax_solve, carry_init, jnp.arange(maxiter))

		primal_sol_x, primal_sol_y, primal_sol_z, alpha_agent, beta_agent, d_agent, lamda_sol_x, lamda_sol_y, lamda_sol_z, s_bounds_x, s_bounds_y, s_bounds_z  = carry_final 
		res, dual_residual = res_tot

		return (d_agent, alpha_agent, beta_agent, primal_sol_x, primal_sol_y, primal_sol_z, lamda_sol_x, lamda_sol_y, lamda_sol_z, s_bounds_x, s_bounds_y, s_bounds_z), (res, dual_residual)

