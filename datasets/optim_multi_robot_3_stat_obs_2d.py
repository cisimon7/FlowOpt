import jax.numpy as jnp
import numpy as np
import scipy
from jax import jit, random, vmap
from .bernstein_coeff import bernstein_coeff_order10_new
from functools import partial
import scipy
import matplotlib.pyplot as plt
import time

from scipy.io import loadmat
import jax.lax as lax
import jax
# jax.config.update("jax_enable_x64", True)



def nudge(x, eps=1E-5):
	mask = jnp.abs(x) <= eps
	return x + (mask * eps)


class learned_multi_agent_optim_main_sf():

	def __init__(self, num_agent, num_batch, num_obs, ra_obs, rb_obs):
		super(learned_multi_agent_optim_main_sf, self).__init__()

		self.num_agent = num_agent
		self.num_batch = num_batch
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
  
		self.A_projection  = jnp.eye(self.nvar*self.num_agent)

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

		self.compute_boundary_vec_batch = (vmap(self.compute_boundary_vec_single, in_axes = (0, 0)  ))
		self.compute_obs_trajectories_batch = vmap(self.compute_obs_trajectories, in_axes = (0, 0, 0, 0)  )

		self.epsilon = 0.00001

		self.A_acc_mat = self.get_A_acc_mat()

	def get_A_acc_mat(self):

		A_acc_mat = np.kron(np.eye(self.num_agent), self.Pddot) ################### smoothness cost of all agents stacked up

		return A_acc_mat
	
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
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( self.rho_projection*np.dot(self.A_projection.T, self.A_projection) + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds)+self.rho_obs*jnp.dot(self.A_obs.T, self.A_obs), A_eq_x.T)  ), 
									 np.hstack((A_eq_x, np.zeros((np.shape(A_eq_x)[0], np.shape(A_eq_x)[0])))))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( self.rho_projection*np.dot(self.A_projection.T, self.A_projection) + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds)+self.rho_obs*jnp.dot(self.A_obs.T, self.A_obs), A_eq_y.T)), 
									 np.hstack((A_eq_y, np.zeros((np.shape(A_eq_y)[0], np.shape(A_eq_y)[0])))))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y
	
	def get_Q_tilde_inv_init(self, Q_x, Q_y, A_fc, A_eq_x, A_eq_y):
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( self.A_projection , A_eq_x.T)  ), 
									 np.hstack((A_eq_x, np.zeros(( np.shape(A_eq_x)[0], np.shape(A_eq_x)[0]))  )))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( self.A_projection , A_eq_y.T)), 
									 np.hstack((A_eq_y, np.zeros(( np.shape(A_eq_y)[0], np.shape(A_eq_y)[0]))   )))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y

	@partial(jit, static_argnums=(0,))
	def compute_obs_trajectories(self, x_obs, y_obs, vx_obs, vy_obs):

		x_obs_traj = (x_obs + vx_obs * self.tot_time[:, jnp.newaxis]).T # num_obs x num
		y_obs_traj = (y_obs + vy_obs * self.tot_time[:, jnp.newaxis]).T
		
		x_obs_traj = x_obs_traj.reshape(self.num_obs*self.num)
		y_obs_traj = y_obs_traj.reshape(self.num_obs*self.num)

		x_obs_traj_joint = jnp.tile(x_obs_traj, (self.num_agent))
		y_obs_traj_joint = jnp.tile(y_obs_traj, (self.num_agent))

		return x_obs_traj_joint, y_obs_traj_joint

	@partial(jit, static_argnums=(0,))
	def compute_boundary_vec_single(self, state_x, state_y):
	
		b_eq_x = state_x.reshape(6, self.num_agent).T 
		b_eq_y = state_y.reshape(6, self.num_agent).T 

		b_eq_x = b_eq_x.reshape(self.num_agent*6)
		b_eq_y = b_eq_y.reshape(self.num_agent*6)

		return b_eq_x, b_eq_y

	@partial(jit, static_argnums=(0,))
	def qp_layer_init(self, b_eq_x_init, b_eq_y_init, c_x_guess, c_y_guess):

		lincost_x = jnp.zeros((self.num_batch, self.nvar*self.num_agent))-jnp.dot(self.A_projection.T, c_x_guess.T).T
		lincost_y = jnp.zeros((self.num_batch, self.nvar*self.num_agent))-jnp.dot(self.A_projection.T, c_y_guess.T).T
		
		sol_x = jnp.dot(self.Q_tilda_inv_init_x, jnp.hstack([-lincost_x, b_eq_x_init]).T).T
		sol_y = jnp.dot(self.Q_tilda_inv_init_y, jnp.hstack([-lincost_y, b_eq_y_init]).T).T
		
		primal_sol_x = sol_x[:, 0:self.nvar*self.num_agent]
		primal_sol_y = sol_y[:, 0:self.nvar*self.num_agent]

		return primal_sol_x, primal_sol_y

	@partial(jit, static_argnums=(0,))	
	def compute_x(self, d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs, c_x_pred, c_y_pred):

		b_agent_x = self.a_agent*d_agent*jnp.cos(alpha_agent)
		b_agent_y = self.a_agent*d_agent*jnp.sin(alpha_agent)

		b_obs_x = x_obs_traj_joint+self.a_obs*d_obs*jnp.cos(alpha_obs)
		b_obs_y = y_obs_traj_joint+self.a_obs*d_obs*jnp.sin(alpha_obs)
		
		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num_batch, self.num  )),  -x_min*jnp.ones((self.num_batch, self.num  ))       ))
		x_max_vec = jnp.tile(x_max_temp, (1, self.num_agent)  )

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num_batch, self.num  )),  -y_min*jnp.ones((self.num_batch, self.num  ))       ))
		y_max_vec = jnp.tile(y_max_temp, (1, self.num_agent)  )

		b_bounds_x = x_max_vec
		b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		b_bounds_y_aug = b_bounds_y-s_bounds_y
  
		lincost_x = -lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_x.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_x_aug.T).T-self.rho_obs*jnp.dot(self.A_obs.T, b_obs_x.T).T-self.rho_projection*jnp.dot(self.A_projection.T, c_x_pred.T).T
		lincost_y = -lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_y.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_y_aug.T).T-self.rho_obs*jnp.dot(self.A_obs.T, b_obs_y.T).T-self.rho_projection*jnp.dot(self.A_projection.T, c_y_pred.T).T
  	
		sol_x = jnp.dot(self.Q_tilda_inv_x, jnp.hstack(( -lincost_x, b_eq_x )).T).T
		sol_y = jnp.dot(self.Q_tilda_inv_y, jnp.hstack(( -lincost_y, b_eq_y )).T).T
  
		################## from here
		primal_sol_x = sol_x[:, 0:self.num_agent*self.nvar]
		primal_sol_y = sol_y[:, 0:self.num_agent*self.nvar]
  
		# s_bounds_x = jnp.maximum( jnp.zeros(( self.num_batch, 2*self.num*self.num_agent )), -jnp.dot(self.A_bounds, primal_sol_x.T).T+b_bounds_x  )
		# s_bounds_y = jnp.maximum( jnp.zeros(( self.num_batch, 2*self.num*self.num_agent )), -jnp.dot(self.A_bounds, primal_sol_y.T).T+b_bounds_y  )

		# res_bounds_x = jnp.dot(self.A_bounds, primal_sol_x.T).T-b_bounds_x+s_bounds_x
		# res_bounds_y = jnp.dot(self.A_bounds, primal_sol_y.T).T-b_bounds_y+s_bounds_y	
 
		return primal_sol_x, primal_sol_y

	@partial(jit, static_argnums=(0,))		
	def compute_alpha_d(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_obs_traj_joint, y_obs_traj_joint, x_min, x_max, y_min, y_max):
	 
		##############computing xi-xj

		wc_alpha_agent = jnp.dot(self.A_fc, primal_sol_x.T).T ### xi-xj
		ws_alpha_agent = jnp.dot(self.A_fc, primal_sol_y.T).T ### yi-yj
		alpha_agent = jnp.arctan2(ws_alpha_agent, nudge(wc_alpha_agent))
  
		r_agent = jnp.sqrt((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+self.epsilon )
  
		d_agent_temp = r_agent
  
		d_agent = jnp.maximum(jnp.ones((self.num_batch, self.num_con*(self.num) )), d_agent_temp )
  

		###################################### for obstacles

		x_extend = jnp.dot(self.A_obs, primal_sol_x.T).T 
		y_extend = jnp.dot(self.A_obs, primal_sol_y.T).T

		wc_alpha_obs = (x_extend - x_obs_traj_joint)
		ws_alpha_obs = (y_extend - y_obs_traj_joint)

		wc_alpha = wc_alpha_obs.reshape(self.num_batch, self.num * self.num_obs*self.num_agent)
		ws_alpha = ws_alpha_obs.reshape(self.num_batch, self.num * self.num_obs*self.num_agent)

		alpha_obs = jnp.arctan2(ws_alpha_obs, nudge(wc_alpha_obs) )
		r_obs = jnp.sqrt((wc_alpha_obs**2/self.a_obs**2)+(ws_alpha_obs**2/self.a_obs**2)+self.epsilon )
  
		# alpha_obs = jnp.arctan2(ws_alpha * self.a_obs, wc_alpha * self.b_obs)
		# c1_d = 1.0 * self.rho_obs*(self.a_obs**2 * jnp.cos(alpha_obs)**2 + self.b_obs**2 * jnp.sin(alpha_obs)**2)
		# c2_d = 1.0 * self.rho_obs*(self.a_obs * wc_alpha * jnp.cos(alpha_obs) + self.b_obs * ws_alpha * jnp.sin(alpha_obs))
  
		d_temp = r_obs
		d_obs = jnp.maximum(jnp.ones((self.num_batch, self.num * self.num_obs*self.num_agent)), d_temp)
  
		res_x_obs_vec = wc_alpha - self.a_obs * d_obs * jnp.cos(alpha_obs)
		res_y_obs_vec = ws_alpha - self.a_obs * d_obs * jnp.sin(alpha_obs)
	
		res_x_agent = wc_alpha_agent-(self.a_agent)*d_agent*jnp.cos(alpha_agent)
		res_y_agent = ws_alpha_agent-(self.a_agent)*d_agent*jnp.sin(alpha_agent)

		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num_batch, self.num  )),  -x_min*jnp.ones((self.num_batch, self.num  ))       ))
		x_max_vec = jnp.tile(x_max_temp, (1, self.num_agent)  )

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num_batch, self.num  )),  -y_min*jnp.ones((self.num_batch, self.num  ))       ))
		y_max_vec = jnp.tile(y_max_temp, (1, self.num_agent)  )

		b_bounds_x = x_max_vec
		# b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		# b_bounds_y_aug = b_bounds_y-s_bounds_y

		s_bounds_x = jnp.maximum( jnp.zeros(( self.num_batch, 2*self.num*self.num_agent )), - jnp.dot(self.A_bounds, primal_sol_x.T).T+b_bounds_x  )
		s_bounds_y = jnp.maximum( jnp.zeros(( self.num_batch, 2*self.num*self.num_agent )), - jnp.dot(self.A_bounds, primal_sol_y.T).T+b_bounds_y  )

		res_bounds_x = jnp.dot(self.A_bounds, primal_sol_x.T).T-b_bounds_x+s_bounds_x
		res_bounds_y = jnp.dot(self.A_bounds, primal_sol_y.T).T-b_bounds_y+s_bounds_y	

		lamda_x = lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, res_x_agent.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_x.T).T-self.rho_obs*jnp.dot(self.A_obs.T, res_x_obs_vec.T).T
		lamda_y = lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, res_y_agent.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_y.T).T-self.rho_obs*jnp.dot(self.A_obs.T, res_y_obs_vec.T).T
			
		primal_residual = jnp.linalg.norm(res_x_agent, axis = 1)+jnp.linalg.norm(res_y_agent, axis = 1)\
  						 +jnp.linalg.norm(res_bounds_x, axis = 1)+jnp.linalg.norm(res_bounds_y, axis = 1)\
						 +jnp.linalg.norm(res_x_obs_vec, axis = 1)+jnp.linalg.norm(res_y_obs_vec, axis = 1)
		
		# primal_residual = jnp.linalg.norm(res_x_agent, axis = 1)**2+jnp.linalg.norm(res_y_agent, axis = 1)**2\
  		# 				 +jnp.linalg.norm(res_bounds_x, axis = 1)**2+jnp.linalg.norm(res_bounds_y, axis = 1)**2\
		# 				 +jnp.linalg.norm(res_x_obs_vec, axis = 1)**2+jnp.linalg.norm(res_y_obs_vec, axis = 1)**2
		
		# primal_residual = jnp.sum(jnp.pow(res_x_agent, 2), axis = 1)+jnp.sum(jnp.pow(res_y_agent, 2), axis = 1)\
  		# 				 +jnp.sum(jnp.pow(res_bounds_x, 2), axis = 1)+jnp.sum(jnp.pow(res_bounds_y, 2), axis = 1)\
		# 				 +jnp.sum(jnp.pow(res_x_obs_vec, 2), axis = 1)+jnp.sum(jnp.pow(res_y_obs_vec, 2), axis = 1)
		
		# primal_residual = jnp.sum(jnp.abs(res_x_agent), axis = 1)+jnp.sum(jnp.abs(res_y_agent), axis = 1)\
  		# 				 +jnp.sum(jnp.abs(res_bounds_x), axis = 1)+jnp.sum(jnp.abs(res_bounds_y), axis = 1)\
		# 				 +jnp.sum(jnp.abs(res_x_obs_vec), axis = 1)+jnp.sum(jnp.abs(res_y_obs_vec), axis = 1)
	   

		return alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs, s_bounds_x, s_bounds_y
	
	@partial(jit, static_argnums=(0,))
	def solve(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, state_x, state_y, x_min, x_max, y_min, y_max, x_obs, y_obs, vx_obs, vy_obs, c_x_pred, c_y_pred):
	
		b_eq_x, b_eq_y = self.compute_boundary_vec_batch(state_x, state_y )
		x_obs_traj_joint, y_obs_traj_joint = self.compute_obs_trajectories_batch(x_obs, y_obs, vx_obs, vy_obs )

		def lax_solve(carry, idx):
	  
			primal_sol_x, primal_sol_y, lamda_x, lamda_y = carry	

			primal_sol_x_prev = primal_sol_x  
			primal_sol_y_prev = primal_sol_y 
   
			lamda_x_prev = lamda_x 
			lamda_y_prev = lamda_y 
	  
			alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs, s_bounds_x, s_bounds_y = self.compute_alpha_d(primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_obs_traj_joint, y_obs_traj_joint, x_min, x_max, y_min, y_max)
			primal_sol_x, primal_sol_y = self.compute_x(d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs, c_x_pred, c_y_pred)
	 
			res = primal_residual 
   
			dual_residual = jnp.linalg.norm( primal_sol_x_prev-primal_sol_x, axis = 1  )+jnp.linalg.norm( primal_sol_y_prev-primal_sol_y, axis = 1  )\
						   +jnp.linalg.norm(lamda_x_prev-lamda_x, axis = 1)+jnp.linalg.norm(lamda_y_prev-lamda_y, axis = 1)
			
			# dual_residual = jnp.linalg.norm( primal_sol_x_prev-primal_sol_x, axis = 1  )**2+jnp.linalg.norm( primal_sol_y_prev-primal_sol_y, axis = 1  )**2\
			# 			   +jnp.linalg.norm(lamda_x_prev-lamda_x, axis = 1)**2+jnp.linalg.norm(lamda_y_prev-lamda_y, axis = 1)**2
			
			# dual_residual = jnp.sum(jnp.pow(primal_sol_x_prev-primal_sol_x, 2), axis=1) + jnp.sum(jnp.pow(primal_sol_y_prev-primal_sol_y, 2), axis=1)\
			# 			   +jnp.sum(jnp.pow(lamda_x_prev-lamda_x, 2), axis=1) + jnp.sum(jnp.pow(lamda_y_prev-lamda_y, 2), axis=1)
			
			# dual_residual = jnp.sum(jnp.abs(primal_sol_x_prev-primal_sol_x), axis = 1  )+jnp.sum(jnp.abs(primal_sol_y_prev-primal_sol_y), axis = 1  )\
			# 			   +jnp.sum(jnp.abs(lamda_x_prev-lamda_x), axis = 1)+jnp.sum(jnp.abs(lamda_y_prev-lamda_y), axis = 1)

			return (primal_sol_x, primal_sol_y, lamda_x, lamda_y), (res, dual_residual)
		 
		
		carry_init = ( primal_sol_x, primal_sol_y, lamda_x, lamda_y  )
		carry_final, res_tot = lax.scan(lax_solve, carry_init, jnp.arange(self.maxiter))

		primal_sol_x, primal_sol_y, lamda_x, lamda_y  = carry_final 
		res_primal_stack, res_fixed_point_stack = res_tot

		accumulated_res_primal = jnp.sum(res_primal_stack, axis = 0)/self.maxiter
		accumulated_res_fixed_point = jnp.sum(res_fixed_point_stack, axis = 0)/self.maxiter	

		return primal_sol_x, primal_sol_y, lamda_x, lamda_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack
	



class learned_multi_agent_optim():

	def __init__(self, num_agent, num_batch, num_obs, ra_obs, rb_obs):
		super(learned_multi_agent_optim, self).__init__()

		self.num_agent = num_agent
		self.num_batch = num_batch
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
		self.weight_smoothness = 10
		
		self.v_max = 3.0
		self.v_min = 0.01

		self.a_max = 5.0
  
		# self.wheel_base = 2.5
		# self.num_mean_update = 4
  
		#################################################
		self.maxiter = 200_000

		######## computing all the necessary matrices
  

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
		self.compute_boundary_vec_batch = (vmap(self.compute_boundary_vec_single, in_axes = (0, 0)  ))
		self.compute_obs_trajectories_batch = vmap(self.compute_obs_trajectories, in_axes = (0, 0, 0, 0)  )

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
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( Q_x + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds)+self.rho_obs*jnp.dot(self.A_obs.T, self.A_obs), A_eq_x.T)  ), 
									 np.hstack((A_eq_x, np.zeros((np.shape(A_eq_x)[0], np.shape(A_eq_x)[0])))))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( Q_y + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds)+self.rho_obs*jnp.dot(self.A_obs.T, self.A_obs), A_eq_y.T)), 
									 np.hstack((A_eq_y, np.zeros((np.shape(A_eq_y)[0], np.shape(A_eq_y)[0])))))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y

	@partial(jit, static_argnums=(0,))
	def compute_obs_trajectories(self, x_obs, y_obs, vx_obs, vy_obs):

		x_obs_traj = (x_obs + vx_obs * self.tot_time[:, jnp.newaxis]).T # num_obs x num
		y_obs_traj = (y_obs + vy_obs * self.tot_time[:, jnp.newaxis]).T
		
		x_obs_traj = x_obs_traj.reshape(self.num_obs*self.num)
		y_obs_traj = y_obs_traj.reshape(self.num_obs*self.num)

		x_obs_traj_joint = jnp.tile(x_obs_traj, (self.num_agent))
		y_obs_traj_joint = jnp.tile(y_obs_traj, (self.num_agent))

		return x_obs_traj_joint, y_obs_traj_joint

	@partial(jit, static_argnums=(0,))
	def compute_boundary_vec_single(self, state_x, state_y):
	
		b_eq_x = state_x.reshape(6, self.num_agent).T 
		b_eq_y = state_y.reshape(6, self.num_agent).T 

		b_eq_x = b_eq_x.reshape(self.num_agent*6)
		b_eq_y = b_eq_y.reshape(self.num_agent*6)

		return b_eq_x, b_eq_y

	@partial(jit, static_argnums=(0,))	
	def compute_x(self, d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs):

		b_agent_x = self.a_agent*d_agent*jnp.cos(alpha_agent)
		b_agent_y = self.a_agent*d_agent*jnp.sin(alpha_agent)

		b_obs_x = x_obs_traj_joint+self.a_obs*d_obs*jnp.cos(alpha_obs)
		b_obs_y = y_obs_traj_joint+self.a_obs*d_obs*jnp.sin(alpha_obs)
		
		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num_batch, self.num  )),  -x_min*jnp.ones((self.num_batch, self.num  ))       ))
		x_max_vec = jnp.tile(x_max_temp, (1, self.num_agent)  )

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num_batch, self.num  )),  -y_min*jnp.ones((self.num_batch, self.num  ))       ))
		y_max_vec = jnp.tile(y_max_temp, (1, self.num_agent)  )

		b_bounds_x = x_max_vec
		b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		b_bounds_y_aug = b_bounds_y-s_bounds_y
  
		lincost_x = -lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_x.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_x_aug.T).T-self.rho_obs*jnp.dot(self.A_obs.T, b_obs_x.T).T
		lincost_y = -lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_y.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_y_aug.T).T-self.rho_obs*jnp.dot(self.A_obs.T, b_obs_y.T).T
  	
		sol_x = jnp.dot(self.Q_tilda_inv_x, jnp.hstack(( -lincost_x, b_eq_x )).T).T
		sol_y = jnp.dot(self.Q_tilda_inv_y, jnp.hstack(( -lincost_y, b_eq_y )).T).T
  
		################## from here
		primal_sol_x = sol_x[:, 0:self.num_agent*self.nvar]
		primal_sol_y = sol_y[:, 0:self.num_agent*self.nvar]
  
		s_bounds_x = jnp.maximum( jnp.zeros(( self.num_batch, 2*self.num*self.num_agent )), -jnp.dot(self.A_bounds, primal_sol_x.T).T+b_bounds_x  )
		s_bounds_y = jnp.maximum( jnp.zeros(( self.num_batch, 2*self.num*self.num_agent )), -jnp.dot(self.A_bounds, primal_sol_y.T).T+b_bounds_y  )

		res_bounds_x = jnp.dot(self.A_bounds, primal_sol_x.T).T-b_bounds_x+s_bounds_x
		res_bounds_y = jnp.dot(self.A_bounds, primal_sol_y.T).T-b_bounds_y+s_bounds_y	
 
		return primal_sol_x, primal_sol_y, s_bounds_x, s_bounds_y, res_bounds_x, res_bounds_y 

	@partial(jit, static_argnums=(0,))		
	def compute_alpha_d(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, res_bounds_x, res_bounds_y, x_obs_traj_joint, y_obs_traj_joint):
	 
		##############computing xi-xj

		wc_alpha_agent = jnp.dot(self.A_fc, primal_sol_x.T).T ### xi-xj
  
		ws_alpha_agent = jnp.dot(self.A_fc, primal_sol_y.T).T ### yi-yj
		alpha_agent = jnp.arctan2(ws_alpha_agent, wc_alpha_agent )
  
		r_agent = jnp.sqrt((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+self.epsilon )

		# c_1_d_agent = 1.0*self.a_agent**2*jnp.sin(beta_agent)**2 - 1.0*self.b_agent**2*jnp.sin(beta_agent)**2 + 1.0*self.b_agent**2
		# c_2_d_agent = 1.0*self.a_agent*wc_alpha_agent*jnp.sin(beta_agent)*jnp.cos(alpha_agent) + 1.0*self.a_agent*ws_alpha_agent*jnp.sin(alpha_agent)*jnp.sin(beta_agent) + 1.0*self.b_agent*wc_beta_agent*jnp.cos(beta_agent)

		# d_agent_temp = c_2_d_agent/c_1_d_agent
  
		d_agent_temp = r_agent
  
		d_agent = jnp.maximum(jnp.ones((self.num_batch, self.num_con*(self.num) )), d_agent_temp )
  

		###################################### for obstacles

		x_extend = jnp.dot(self.A_obs, primal_sol_x.T).T 
		y_extend = jnp.dot(self.A_obs, primal_sol_y.T).T

		# x_extend = jnp.tile(x, (1, self.num_obs))
		# y_extend = jnp.tile(y, (1, self.num_obs))

		wc_alpha_obs = (x_extend - x_obs_traj_joint)
		ws_alpha_obs = (y_extend - y_obs_traj_joint)

		wc_alpha = wc_alpha_obs.reshape(self.num_batch, self.num * self.num_obs*self.num_agent)
		ws_alpha = ws_alpha_obs.reshape(self.num_batch, self.num * self.num_obs*self.num_agent)

		alpha_obs = jnp.arctan2(ws_alpha_obs, wc_alpha_obs )
		r_obs = jnp.sqrt((wc_alpha_obs**2/self.a_obs**2)+(ws_alpha_obs**2/self.a_obs**2)+self.epsilon )
  
		# alpha_obs = jnp.arctan2(ws_alpha * self.a_obs, wc_alpha * self.b_obs)
		# c1_d = 1.0 * self.rho_obs*(self.a_obs**2 * jnp.cos(alpha_obs)**2 + self.b_obs**2 * jnp.sin(alpha_obs)**2)
		# c2_d = 1.0 * self.rho_obs*(self.a_obs * wc_alpha * jnp.cos(alpha_obs) + self.b_obs * ws_alpha * jnp.sin(alpha_obs))
  
		d_temp = r_obs
		d_obs = jnp.maximum(jnp.ones((self.num_batch, self.num * self.num_obs*self.num_agent)), d_temp)
  
		res_x_obs_vec = wc_alpha - self.a_obs * d_obs * jnp.cos(alpha_obs)
		res_y_obs_vec = ws_alpha - self.a_obs * d_obs * jnp.sin(alpha_obs)
	
		res_x_agent = wc_alpha_agent-(self.a_agent)*d_agent*jnp.cos(alpha_agent)
		res_y_agent = ws_alpha_agent-(self.a_agent)*d_agent*jnp.sin(alpha_agent)
	
		lamda_x = lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, res_x_agent.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_x.T).T-self.rho_obs*jnp.dot(self.A_obs.T, res_x_obs_vec.T).T
		lamda_y = lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, res_y_agent.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_y.T).T-self.rho_obs*jnp.dot(self.A_obs.T, res_y_obs_vec.T).T
			
		primal_residual = jnp.linalg.norm(res_x_agent, axis = 1)+jnp.linalg.norm(res_y_agent, axis = 1)\
  						 +jnp.linalg.norm(res_bounds_x, axis = 1)+jnp.linalg.norm(res_bounds_y, axis = 1)\
						 +jnp.linalg.norm(res_x_obs_vec, axis = 1)+jnp.linalg.norm(res_y_obs_vec, axis = 1)
	   

		return alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs
	
	@partial(jit, static_argnums=(0,))
	def solve(self, d_agent, alpha_agent, lamda_x, lamda_y, state_x, state_y, s_bounds_x, s_bounds_y, x_min, x_max, y_min, y_max, x_obs, y_obs, vx_obs, vy_obs, alpha_obs, d_obs):
	
		b_eq_x, b_eq_y = self.compute_boundary_vec_batch(state_x, state_y )

		alpha_agent_init = alpha_agent 
		d_agent_init = d_agent  
		lamda_x_init = lamda_x 
		lamda_y_init = lamda_y  

		primal_sol_x_init = jnp.zeros(( self.num_batch, self.nvar*self.num_agent   ))
		primal_sol_y_init = jnp.zeros(( self.num_batch, self.nvar*self.num_agent   ))
		
		s_bounds_x_init = s_bounds_x 
		s_bounds_y_init = s_bounds_y 
		alpha_obs_init = alpha_obs 
		d_obs_init = d_obs
  
		x_obs_traj_joint, y_obs_traj_joint = self.compute_obs_trajectories_batch(x_obs, y_obs, vx_obs, vy_obs )

		def lax_solve(carry, idx):
	  
			primal_sol_x, primal_sol_y, alpha_agent, d_agent, lamda_x, lamda_y, s_bounds_x, s_bounds_y, alpha_obs, d_obs  = carry	

			primal_sol_x_prev = primal_sol_x  
			primal_sol_y_prev = primal_sol_y 
   
			lamda_x_prev = lamda_x 
			lamda_y_prev = lamda_y 
	  
			primal_sol_x, primal_sol_y, s_bounds_x, s_bounds_y, res_bounds_x, res_bounds_y   = self.compute_x(d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs)
			alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs = self.compute_alpha_d(primal_sol_x, primal_sol_y, lamda_x, lamda_y, res_bounds_x, res_bounds_y, x_obs_traj_joint, y_obs_traj_joint)
	 
			res = primal_residual 
   
			dual_residual = jnp.linalg.norm( primal_sol_x_prev-primal_sol_x, axis = 1  )+jnp.linalg.norm( primal_sol_y_prev-primal_sol_y, axis = 1  )\
						   +jnp.linalg.norm(lamda_x_prev-lamda_x, axis = 1)+jnp.linalg.norm(lamda_y_prev-lamda_y, axis = 1)
  

			return (primal_sol_x, primal_sol_y, alpha_agent, d_agent, lamda_x, lamda_y, s_bounds_x, s_bounds_y, alpha_obs, d_obs ), (res, dual_residual)
		 
		
		carry_init = ( primal_sol_x_init, primal_sol_y_init, alpha_agent_init, d_agent_init, lamda_x_init, lamda_y_init, s_bounds_x_init, s_bounds_y_init, alpha_obs_init, d_obs_init  )
		carry_final, res_tot = lax.scan(lax_solve, carry_init, jnp.arange(self.maxiter))

		primal_sol_x, primal_sol_y, alpha_agent, d_agent, lamda_x, lamda_y, s_bounds_x, s_bounds_y, alpha_obs, d_obs  = carry_final 
		res, dual_residual = res_tot

		return primal_sol_x, primal_sol_y, lamda_x, lamda_y, res, dual_residual
	



class learned_multi_agent_optim_single():

	def __init__(self, num_agent, num_obs, ra_obs, rb_obs):
		super(learned_multi_agent_optim_single, self).__init__()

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
		self.weight_smoothness = 10
		
		self.v_max = 3.0
		self.v_min = 0.01

		self.a_max = 5.0
  
		# self.wheel_base = 2.5
		# self.num_mean_update = 4
  
		#################################################
		self.maxiter = 200_000

		######## computing all the necessary matrices
  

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
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( Q_x + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds)+self.rho_obs*jnp.dot(self.A_obs.T, self.A_obs), A_eq_x.T)  ), 
									 np.hstack((A_eq_x, np.zeros((np.shape(A_eq_x)[0], np.shape(A_eq_x)[0])))))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( Q_y + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds)+self.rho_obs*jnp.dot(self.A_obs.T, self.A_obs), A_eq_y.T)), 
									 np.hstack((A_eq_y, np.zeros((np.shape(A_eq_y)[0], np.shape(A_eq_y)[0])))))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y

	@partial(jit, static_argnums=(0,))
	def compute_obs_trajectories(self, x_obs, y_obs, vx_obs, vy_obs):

		x_obs_traj = (x_obs + vx_obs * self.tot_time[:, jnp.newaxis]).T # num_obs x num
		y_obs_traj = (y_obs + vy_obs * self.tot_time[:, jnp.newaxis]).T
		
		x_obs_traj = x_obs_traj.reshape(self.num_obs*self.num)
		y_obs_traj = y_obs_traj.reshape(self.num_obs*self.num)

		x_obs_traj_joint = jnp.tile(x_obs_traj, (self.num_agent))
		y_obs_traj_joint = jnp.tile(y_obs_traj, (self.num_agent))

		return x_obs_traj_joint, y_obs_traj_joint

	@partial(jit, static_argnums=(0,))
	def compute_boundary_vec_single(self, state_x, state_y):
	
		b_eq_x = state_x.reshape(6, self.num_agent).T 
		b_eq_y = state_y.reshape(6, self.num_agent).T 

		b_eq_x = b_eq_x.reshape(self.num_agent*6)
		b_eq_y = b_eq_y.reshape(self.num_agent*6)

		return b_eq_x, b_eq_y

	@partial(jit, static_argnums=(0,))	
	def compute_x(self, d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs):

		b_agent_x = self.a_agent*d_agent*jnp.cos(alpha_agent)
		b_agent_y = self.a_agent*d_agent*jnp.sin(alpha_agent)

		b_obs_x = x_obs_traj_joint+self.a_obs*d_obs*jnp.cos(alpha_obs)
		b_obs_y = y_obs_traj_joint+self.a_obs*d_obs*jnp.sin(alpha_obs)
		
		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num)), -x_min*jnp.ones((self.num))))
		x_max_vec = jnp.tile(x_max_temp, (self.num_agent))

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num)), -y_min*jnp.ones((self.num))))
		y_max_vec = jnp.tile(y_max_temp, (self.num_agent))

		b_bounds_x = x_max_vec
		b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		b_bounds_y_aug = b_bounds_y-s_bounds_y
  
		lincost_x = -lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_x)-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_x_aug)-self.rho_obs*jnp.dot(self.A_obs.T, b_obs_x)
		lincost_y = -lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_y)-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_y_aug)-self.rho_obs*jnp.dot(self.A_obs.T, b_obs_y)
  	
		sol_x = jnp.dot(self.Q_tilda_inv_x, jnp.hstack(( -lincost_x, b_eq_x )))
		sol_y = jnp.dot(self.Q_tilda_inv_y, jnp.hstack(( -lincost_y, b_eq_y )))
  
		################## from here
		primal_sol_x = sol_x[0:self.num_agent*self.nvar]
		primal_sol_y = sol_y[0:self.num_agent*self.nvar]
  
		s_bounds_x = jnp.maximum( jnp.zeros((2*self.num*self.num_agent)), -jnp.dot(self.A_bounds, primal_sol_x)+b_bounds_x  )
		s_bounds_y = jnp.maximum( jnp.zeros((2*self.num*self.num_agent)), -jnp.dot(self.A_bounds, primal_sol_y)+b_bounds_y  )

		res_bounds_x = jnp.dot(self.A_bounds, primal_sol_x)-b_bounds_x+s_bounds_x
		res_bounds_y = jnp.dot(self.A_bounds, primal_sol_y)-b_bounds_y+s_bounds_y	
 
		return primal_sol_x, primal_sol_y, s_bounds_x, s_bounds_y, res_bounds_x, res_bounds_y 

	@partial(jit, static_argnums=(0,))		
	def compute_alpha_d(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, res_bounds_x, res_bounds_y, x_obs_traj_joint, y_obs_traj_joint):
	 
		##############computing xi-xj

		wc_alpha_agent = jnp.dot(self.A_fc, primal_sol_x) ### xi-xj
  
		ws_alpha_agent = jnp.dot(self.A_fc, primal_sol_y) ### yi-yj
		alpha_agent = jnp.arctan2(ws_alpha_agent, wc_alpha_agent )
  
		r_agent = jnp.sqrt((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+self.epsilon )

		# c_1_d_agent = 1.0*self.a_agent**2*jnp.sin(beta_agent)**2 - 1.0*self.b_agent**2*jnp.sin(beta_agent)**2 + 1.0*self.b_agent**2
		# c_2_d_agent = 1.0*self.a_agent*wc_alpha_agent*jnp.sin(beta_agent)*jnp.cos(alpha_agent) + 1.0*self.a_agent*ws_alpha_agent*jnp.sin(alpha_agent)*jnp.sin(beta_agent) + 1.0*self.b_agent*wc_beta_agent*jnp.cos(beta_agent)

		# d_agent_temp = c_2_d_agent/c_1_d_agent
  
		d_agent_temp = r_agent
  
		d_agent = jnp.maximum(jnp.ones((self.num_con*(self.num) )), d_agent_temp )
  

		###################################### for obstacles

		x_extend = jnp.dot(self.A_obs, primal_sol_x) 
		y_extend = jnp.dot(self.A_obs, primal_sol_y)

		# x_extend = jnp.tile(x, (1, self.num_obs))
		# y_extend = jnp.tile(y, (1, self.num_obs))

		wc_alpha_obs = (x_extend - x_obs_traj_joint)
		ws_alpha_obs = (y_extend - y_obs_traj_joint)

		wc_alpha = wc_alpha_obs.reshape(self.num * self.num_obs*self.num_agent)
		ws_alpha = ws_alpha_obs.reshape(self.num * self.num_obs*self.num_agent)

		alpha_obs = jnp.arctan2(ws_alpha_obs, wc_alpha_obs )
		r_obs = jnp.sqrt((wc_alpha_obs**2/self.a_obs**2)+(ws_alpha_obs**2/self.a_obs**2)+self.epsilon )
  
		# alpha_obs = jnp.arctan2(ws_alpha * self.a_obs, wc_alpha * self.b_obs)
		# c1_d = 1.0 * self.rho_obs*(self.a_obs**2 * jnp.cos(alpha_obs)**2 + self.b_obs**2 * jnp.sin(alpha_obs)**2)
		# c2_d = 1.0 * self.rho_obs*(self.a_obs * wc_alpha * jnp.cos(alpha_obs) + self.b_obs * ws_alpha * jnp.sin(alpha_obs))
  
		d_temp = r_obs
		d_obs = jnp.maximum(jnp.ones((self.num * self.num_obs*self.num_agent)), d_temp)
  
		res_x_obs_vec = wc_alpha - self.a_obs * d_obs * jnp.cos(alpha_obs)
		res_y_obs_vec = ws_alpha - self.a_obs * d_obs * jnp.sin(alpha_obs)
	
		res_x_agent = wc_alpha_agent-(self.a_agent)*d_agent*jnp.cos(alpha_agent)
		res_y_agent = ws_alpha_agent-(self.a_agent)*d_agent*jnp.sin(alpha_agent)
	
		lamda_x = lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, res_x_agent)-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_x)-self.rho_obs*jnp.dot(self.A_obs.T, res_x_obs_vec)
		lamda_y = lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, res_y_agent)-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_y)-self.rho_obs*jnp.dot(self.A_obs.T, res_y_obs_vec)
			
		primal_residual = jnp.linalg.norm(res_x_agent, axis = 0)+jnp.linalg.norm(res_y_agent, axis = 0)\
  						 +jnp.linalg.norm(res_bounds_x, axis = 0)+jnp.linalg.norm(res_bounds_y, axis = 0)\
						 +jnp.linalg.norm(res_x_obs_vec, axis = 0)+jnp.linalg.norm(res_y_obs_vec, axis = 0)
	   

		return alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs
	
	@partial(jit, static_argnums=(0,))
	def solve(self, d_agent, alpha_agent, lamda_x, lamda_y, state_x, state_y, s_bounds_x, s_bounds_y, x_min, x_max, y_min, y_max, x_obs, y_obs, vx_obs, vy_obs, alpha_obs, d_obs):
	
		b_eq_x, b_eq_y = self.compute_boundary_vec_single(state_x, state_y )

		alpha_agent_init = alpha_agent 
		d_agent_init = d_agent  
		lamda_x_init = lamda_x 
		lamda_y_init = lamda_y  

		primal_sol_x_init = jnp.zeros((self.nvar*self.num_agent))
		primal_sol_y_init = jnp.zeros((self.nvar*self.num_agent))
		
		s_bounds_x_init = s_bounds_x 
		s_bounds_y_init = s_bounds_y 
		alpha_obs_init = alpha_obs 
		d_obs_init = d_obs
  
		x_obs_traj_joint, y_obs_traj_joint = self.compute_obs_trajectories(x_obs, y_obs, vx_obs, vy_obs )

		def lax_solve(carry, idx):
	  
			primal_sol_x, primal_sol_y, alpha_agent, d_agent, lamda_x, lamda_y, s_bounds_x, s_bounds_y, alpha_obs, d_obs  = carry	

			primal_sol_x_prev = primal_sol_x  
			primal_sol_y_prev = primal_sol_y 
   
			lamda_x_prev = lamda_x 
			lamda_y_prev = lamda_y 
	  
			primal_sol_x, primal_sol_y, s_bounds_x, s_bounds_y, res_bounds_x, res_bounds_y   = self.compute_x(d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs)
			alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs = self.compute_alpha_d(primal_sol_x, primal_sol_y, lamda_x, lamda_y, res_bounds_x, res_bounds_y, x_obs_traj_joint, y_obs_traj_joint)
	 
			res = primal_residual 
   
			dual_residual = jnp.linalg.norm( primal_sol_x_prev-primal_sol_x, axis = 0)+jnp.linalg.norm( primal_sol_y_prev-primal_sol_y, axis = 0)\
						   +jnp.linalg.norm(lamda_x_prev-lamda_x, axis = 0)+jnp.linalg.norm(lamda_y_prev-lamda_y, axis = 0)
  
			return (primal_sol_x, primal_sol_y, alpha_agent, d_agent, lamda_x, lamda_y, s_bounds_x, s_bounds_y, alpha_obs, d_obs ), (res, dual_residual)
		 
		
		carry_init = ( primal_sol_x_init, primal_sol_y_init, alpha_agent_init, d_agent_init, lamda_x_init, lamda_y_init, s_bounds_x_init, s_bounds_y_init, alpha_obs_init, d_obs_init  )
		carry_final, res_tot = lax.scan(lax_solve, carry_init, jnp.arange(self.maxiter))

		primal_sol_x, primal_sol_y, alpha_agent, d_agent, lamda_x, lamda_y, s_bounds_x, s_bounds_y, alpha_obs, d_obs  = carry_final 
		res, dual_residual = res_tot

		return primal_sol_x, primal_sol_y, lamda_x, lamda_y, res, dual_residual
	


class learned_multi_agent_optim_single_sf():

	def __init__(self, num_agent, num_obs, ra_obs, rb_obs):
		super(learned_multi_agent_optim_single_sf, self).__init__()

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
		self.weight_smoothness = 10
		
		self.v_max = 3.0
		self.v_min = 0.01

		self.a_max = 5.0
  
		# self.wheel_base = 2.5
		# self.num_mean_update = 4
  
		#################################################
		self.maxiter = 200_000

		######## computing all the necessary matrices
  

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
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( Q_x + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds)+self.rho_obs*jnp.dot(self.A_obs.T, self.A_obs), A_eq_x.T)  ), 
									 np.hstack((A_eq_x, np.zeros((np.shape(A_eq_x)[0], np.shape(A_eq_x)[0])))))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( Q_y + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds)+self.rho_obs*jnp.dot(self.A_obs.T, self.A_obs), A_eq_y.T)), 
									 np.hstack((A_eq_y, np.zeros((np.shape(A_eq_y)[0], np.shape(A_eq_y)[0])))))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y

	@partial(jit, static_argnums=(0,))
	def compute_obs_trajectories(self, x_obs, y_obs, vx_obs, vy_obs):

		x_obs_traj = (x_obs + vx_obs * self.tot_time[:, jnp.newaxis]).T # num_obs x num
		y_obs_traj = (y_obs + vy_obs * self.tot_time[:, jnp.newaxis]).T
		
		x_obs_traj = x_obs_traj.reshape(self.num_obs*self.num)
		y_obs_traj = y_obs_traj.reshape(self.num_obs*self.num)

		x_obs_traj_joint = jnp.tile(x_obs_traj, (self.num_agent))
		y_obs_traj_joint = jnp.tile(y_obs_traj, (self.num_agent))

		return x_obs_traj_joint, y_obs_traj_joint

	@partial(jit, static_argnums=(0,))
	def compute_boundary_vec_single(self, state_x, state_y):
	
		b_eq_x = state_x.reshape(6, self.num_agent).T 
		b_eq_y = state_y.reshape(6, self.num_agent).T 

		b_eq_x = b_eq_x.reshape(self.num_agent*6)
		b_eq_y = b_eq_y.reshape(self.num_agent*6)

		return b_eq_x, b_eq_y

	@partial(jit, static_argnums=(0,))	
	def compute_x(self, d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs, c_x_pred, c_y_pred):

		b_agent_x = self.a_agent*d_agent*jnp.cos(alpha_agent)
		b_agent_y = self.a_agent*d_agent*jnp.sin(alpha_agent)

		b_obs_x = x_obs_traj_joint+self.a_obs*d_obs*jnp.cos(alpha_obs)
		b_obs_y = y_obs_traj_joint+self.a_obs*d_obs*jnp.sin(alpha_obs)
		
		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num)), -x_min*jnp.ones((self.num))))
		x_max_vec = jnp.tile(x_max_temp, (self.num_agent))

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num)), -y_min*jnp.ones((self.num))))
		y_max_vec = jnp.tile(y_max_temp, (self.num_agent))

		b_bounds_x = x_max_vec
		b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		b_bounds_y_aug = b_bounds_y-s_bounds_y
  
		lincost_x = -lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_x)-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_x_aug)-self.rho_obs*jnp.dot(self.A_obs.T, b_obs_x)
		lincost_y = -lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_y)-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_y_aug)-self.rho_obs*jnp.dot(self.A_obs.T, b_obs_y)
  	
		sol_x = jnp.dot(self.Q_tilda_inv_x, jnp.hstack(( -lincost_x, b_eq_x )))
		sol_y = jnp.dot(self.Q_tilda_inv_y, jnp.hstack(( -lincost_y, b_eq_y )))
  
		################## from here
		primal_sol_x = sol_x[0:self.num_agent*self.nvar]
		primal_sol_y = sol_y[0:self.num_agent*self.nvar]
 
		return primal_sol_x, primal_sol_y

	@partial(jit, static_argnums=(0,))		
	def compute_alpha_d(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_obs_traj_joint, y_obs_traj_joint, x_min, x_max, y_min, y_max):
	 
		##############computing xi-xj

		wc_alpha_agent = jnp.dot(self.A_fc, primal_sol_x) ### xi-xj
		ws_alpha_agent = jnp.dot(self.A_fc, primal_sol_y) ### yi-yj
		alpha_agent = jnp.arctan2(ws_alpha_agent, wc_alpha_agent )
  
		r_agent = jnp.sqrt((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+self.epsilon )

		d_agent_temp = r_agent
  
		d_agent = jnp.maximum(jnp.ones((self.num_con*(self.num) )), d_agent_temp )
  

		###################################### for obstacles

		x_extend = jnp.dot(self.A_obs, primal_sol_x) 
		y_extend = jnp.dot(self.A_obs, primal_sol_y)

		wc_alpha_obs = (x_extend - x_obs_traj_joint)
		ws_alpha_obs = (y_extend - y_obs_traj_joint)

		wc_alpha = wc_alpha_obs.reshape(self.num * self.num_obs*self.num_agent)
		ws_alpha = ws_alpha_obs.reshape(self.num * self.num_obs*self.num_agent)

		alpha_obs = jnp.arctan2(ws_alpha_obs, wc_alpha_obs )
		r_obs = jnp.sqrt((wc_alpha_obs**2/self.a_obs**2)+(ws_alpha_obs**2/self.a_obs**2)+self.epsilon )
  
		d_temp = r_obs
		d_obs = jnp.maximum(jnp.ones((self.num * self.num_obs*self.num_agent)), d_temp)
  
		res_x_obs_vec = wc_alpha - self.a_obs * d_obs * jnp.cos(alpha_obs)
		res_y_obs_vec = ws_alpha - self.a_obs * d_obs * jnp.sin(alpha_obs)
	
		res_x_agent = wc_alpha_agent-(self.a_agent)*d_agent*jnp.cos(alpha_agent)
		res_y_agent = ws_alpha_agent-(self.a_agent)*d_agent*jnp.sin(alpha_agent)


		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num)), -x_min*jnp.ones((self.num))))
		x_max_vec = jnp.tile(x_max_temp, (self.num_agent)  )

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num)), -y_min*jnp.ones((self.num))))
		y_max_vec = jnp.tile(y_max_temp, (self.num_agent))

		b_bounds_x = x_max_vec
		b_bounds_y = y_max_vec

		s_bounds_x = jnp.maximum(jnp.zeros((2*self.num*self.num_agent)), - jnp.dot(self.A_bounds, primal_sol_x)+b_bounds_x)
		s_bounds_y = jnp.maximum(jnp.zeros((2*self.num*self.num_agent)), - jnp.dot(self.A_bounds, primal_sol_y)+b_bounds_y)

		res_bounds_x = jnp.dot(self.A_bounds, primal_sol_x)-b_bounds_x+s_bounds_x
		res_bounds_y = jnp.dot(self.A_bounds, primal_sol_y)-b_bounds_y+s_bounds_y	
	
		lamda_x = lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, res_x_agent)-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_x)-self.rho_obs*jnp.dot(self.A_obs.T, res_x_obs_vec)
		lamda_y = lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, res_y_agent)-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_y)-self.rho_obs*jnp.dot(self.A_obs.T, res_y_obs_vec)
			
		primal_residual = jnp.linalg.norm(res_x_agent, axis = 0)+jnp.linalg.norm(res_y_agent, axis = 0)\
  						 +jnp.linalg.norm(res_bounds_x, axis = 0)+jnp.linalg.norm(res_bounds_y, axis = 0)\
						 +jnp.linalg.norm(res_x_obs_vec, axis = 0)+jnp.linalg.norm(res_y_obs_vec, axis = 0)
	   
		return alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs, s_bounds_x, s_bounds_y
	
	@partial(jit, static_argnums=(0,))
	def solve(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, state_x, state_y, x_min, x_max, y_min, y_max, x_obs, y_obs, vx_obs, vy_obs, c_x_pred, c_y_pred):
	
		b_eq_x, b_eq_y = self.compute_boundary_vec_single(state_x, state_y )
		x_obs_traj_joint, y_obs_traj_joint = self.compute_obs_trajectories(x_obs, y_obs, vx_obs, vy_obs )

		def lax_solve(carry, idx):
	  
			primal_sol_x, primal_sol_y, lamda_x, lamda_y  = carry	

			primal_sol_x_prev = primal_sol_x  
			primal_sol_y_prev = primal_sol_y 
   
			lamda_x_prev = lamda_x 
			lamda_y_prev = lamda_y 
	  
			alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs, s_bounds_x, s_bounds_y = self.compute_alpha_d(primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_obs_traj_joint, y_obs_traj_joint, x_min, x_max, y_min, y_max)
			primal_sol_x, primal_sol_y = self.compute_x(d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs, c_x_pred, c_y_pred)
	 
			res = primal_residual 
   
			dual_residual = jnp.linalg.norm( primal_sol_x_prev-primal_sol_x, axis = 0)+jnp.linalg.norm( primal_sol_y_prev-primal_sol_y, axis = 0)\
						   +jnp.linalg.norm(lamda_x_prev-lamda_x, axis = 0)+jnp.linalg.norm(lamda_y_prev-lamda_y, axis = 0)
  
			return (primal_sol_x, primal_sol_y, lamda_x, lamda_y), (res, dual_residual)
		 
		
		carry_init = ( primal_sol_x, primal_sol_y, lamda_x, lamda_y  )
		carry_final, res_tot = lax.scan(lax_solve, carry_init, jnp.arange(self.maxiter))

		primal_sol_x, primal_sol_y, lamda_x, lamda_y  = carry_final 
		res, dual_residual = res_tot

		return primal_sol_x, primal_sol_y, lamda_x, lamda_y, res, dual_residual
	



class learned_multi_agent_optim_main:
	
	def __init__(self, num_batch, num_agent, t_fin=5, num=50, a_agent=0.4, b_agent=0.8):
		self.num_agent = num_agent
		self.num_batch = num_batch
		self.num_con = int(scipy.special.binom(self.num_agent,2))

		self.t_fin = t_fin
		self.num = num

		self.t = self.t_fin/self.num
		
		self.tot_time = np.linspace(0, self.t_fin, self.num)
		tot_time_copy = self.tot_time.reshape(self.num, 1)
		
		self.P, self.Pdot, self.Pddot = bernstein_coeff_order10_new(10, tot_time_copy[0], tot_time_copy[-1], tot_time_copy)
		self.P, self.Pdot, self.Pddot = jnp.asarray(self.P), jnp.asarray(self.Pdot), jnp.asarray(self.Pddot)
		self.nvar = jnp.shape(self.P)[1]
	
		self.a_agent = a_agent
		self.b_agent = b_agent

		self.v_max = 3.0
		self.v_min = 0.01

		self.a_max = 5.0
		
		# Parameters
		self.rho_agent = 1.0
		self.rho_ineq = 1.0
		self.rho_bounds = 1.0
		self.rho_ell = 1.0
		self.rho_projection = 1.00
		self.weight_smoothness = 2.5

		self.maxiter_1 = 200

		self.A_projection  = np.eye(self.nvar*self.num_agent)
		A_bounds, A_bounds_single_agent = self.get_A_bounds()
  
		self.A_bounds = A_bounds
		self.A_bounds_single_agent = A_bounds_single_agent
  
		self.Q_x = self.get_Q_x()
		
		self.Q_y = self.get_Q_y()
	
		
		A_fc = self.get_A_fc()
		self.A_fc = A_fc
		
		A_eq = self.get_A_eq()
		self.A_eq_x = A_eq 
		self.A_eq_y = self.A_eq_x 

		A_eq_init = self.get_A_eq_init()
		self.A_eq_init = A_eq_init
  
		self.Q_tilda_inv_x, self.Q_tilda_inv_y  = self.get_Q_tilde_inv(self.Q_x, self.Q_y, self.A_fc, self.A_eq_x, self.A_eq_y)
		self.Q_tilda_inv_init_x, self.Q_tilda_inv_init_y = self.get_Q_tilde_inv_init(self.Q_x, self.Q_y, self.A_fc, self.A_eq_x, self.A_eq_y)

		self.A_acc_mat = self.get_A_acc_mat()
		self.epsilon = 0.000001

		self.compute_boundary_vec_batch = jax.vmap(self.compute_boundary_vec_single, in_axes = (0, 0))
		
	def get_A_acc_mat(self):
		A_acc_mat = np.kron(np.eye(self.num_agent), self.Pddot) 
		return A_acc_mat
			
	def get_A_bounds(self):
		A_bounds_single_agent = np.vstack(( self.P, -self.P    ))
		return np.kron(np.eye(self.num_agent), A_bounds_single_agent), A_bounds_single_agent
 
	def get_A_fc(self):
		def get_A_r(i):
			tmp = np.hstack((np.zeros((i, self.num_agent-i)), - np.eye(i)) )
			tmp[:,self.num_agent-i-1]=1
			return tmp

		tmp = np.vstack([get_A_r(i) for i in np.arange(self.num_agent-1, 0, -1)])
		return np.kron(tmp, self.P)

	def get_A_eq(self):
		return np.kron(np.eye(self.num_agent), np.vstack([self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1] ]))
 
	def get_A_eq_init(self):
		return np.kron(np.eye(self.num_agent), np.vstack([self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1] ] ))

	def get_Q_x(self):
		Q = np.kron(np.eye(self.num_agent), self.weight_smoothness*np.dot(self.Pddot.T, self.Pddot))
		return Q

	def get_Q_y(self):
		Q = np.kron(np.eye(self.num_agent), self.weight_smoothness*np.dot(self.Pddot.T, self.Pddot))
		return Q

	def get_Q_tilde_inv(self, Q_x, Q_y, A_fc, A_eq_x, A_eq_y):
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( self.rho_projection*self.A_projection + self.rho_agent*jnp.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds), A_eq_x.T)  ), 
									 np.hstack((A_eq_x, np.zeros(( A_eq_x.shape[0], A_eq_x.shape[0])))))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( self.rho_projection*self.A_projection + self.rho_agent*jnp.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds), A_eq_y.T)), 
									 np.hstack((A_eq_y, np.zeros(( A_eq_y.shape[0], A_eq_y.shape[0])))))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y

	def get_Q_tilde_inv_init(self, Q_x, Q_y, A_fc, A_eq_x, A_eq_y):
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( self.A_projection , A_eq_x.T)  ), 
									 np.hstack((A_eq_x, np.zeros(( A_eq_x.shape[0], A_eq_x.shape[0])))))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( self.A_projection , A_eq_y.T)), 
									 np.hstack((A_eq_y, np.zeros(( A_eq_y.shape[0], A_eq_y.shape[0])))))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y

	# @partial(jax.jit, static_argnums=(0,))
	def qp_layer_init(self, b_eq_x_init, b_eq_y_init, c_x_guess, c_y_guess):

		lincost_x = jnp.zeros((self.num_batch, self.nvar*self.num_agent))-jnp.dot(self.A_projection.T, c_x_guess.T).T
		lincost_y = jnp.zeros((self.num_batch, self.nvar*self.num_agent))-jnp.dot(self.A_projection.T, c_y_guess.T).T
		
		sol_x = jnp.dot(self.Q_tilda_inv_init_x, jnp.hstack([-lincost_x, b_eq_x_init]).T).T
		sol_y = jnp.dot(self.Q_tilda_inv_init_y, jnp.hstack([-lincost_y, b_eq_y_init]).T).T
		
		primal_sol_x = sol_x[:, 0:self.nvar*self.num_agent]
		primal_sol_y = sol_y[:, 0:self.nvar*self.num_agent]

		return primal_sol_x, primal_sol_y

	# @partial(jax.jit, static_argnums=(0,))
	def compute_boundary_vec_single(self, state_x, state_y):

		b_eq_x = state_x.reshape(6, self.num_agent).T
		b_eq_y = state_y.reshape(6, self.num_agent).T 
		
		b_eq_x = b_eq_x.reshape(self.num_agent*(6))
		b_eq_y = b_eq_y.reshape(self.num_agent*(6))

		return b_eq_x, b_eq_y
	
	# @partial(jax.jit, static_argnums=(0,))
	def compute_x(self, d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, c_x_pred, c_y_pred):

		b_agent_x = self.a_agent*d_agent*jnp.cos(alpha_agent)
		b_agent_y = self.a_agent*d_agent*jnp.sin(alpha_agent)
		
		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num_batch, self.num)),  -x_min*jnp.ones((self.num_batch, self.num))))
		x_max_vec = jnp.tile(x_max_temp, (1, self.num_agent)  )

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num_batch, self.num)),  -y_min*jnp.ones((self.num_batch, self.num))))
		y_max_vec = jnp.tile(y_max_temp, (1, self.num_agent)  )

		b_bounds_x = x_max_vec
		b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		b_bounds_y_aug = b_bounds_y-s_bounds_y
 	
		lincost_x = -lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_x.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_x_aug.T).T-self.rho_projection*jnp.dot(self.A_projection.T, c_x_pred.T).T
		lincost_y = -lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_y.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_y_aug.T).T-self.rho_projection*jnp.dot(self.A_projection.T, c_y_pred.T).T
  	
		sol_x = jnp.dot(self.Q_tilda_inv_x, jnp.hstack(( -lincost_x, b_eq_x )).T).T
		sol_y = jnp.dot(self.Q_tilda_inv_y, jnp.hstack(( -lincost_y, b_eq_y )).T).T

		################## from here
		primal_sol_x = sol_x[:, 0:self.num_agent*self.nvar]
		primal_sol_y = sol_y[:, 0:self.num_agent*self.nvar]
  
		s_bounds_x = jnp.maximum(jnp.zeros((self.num_batch, 2*self.num*self.num_agent )), - jnp.dot(self.A_bounds, primal_sol_x.T).T + b_bounds_x  )
		s_bounds_y = jnp.maximum(jnp.zeros((self.num_batch, 2*self.num*self.num_agent )), - jnp.dot(self.A_bounds, primal_sol_y.T).T + b_bounds_y  )
		
		res_bounds_x = jnp.dot(self.A_bounds, primal_sol_x.T).T-b_bounds_x+s_bounds_x
		res_bounds_y = jnp.dot(self.A_bounds, primal_sol_y.T).T-b_bounds_y+s_bounds_y	
 
		return primal_sol_x, primal_sol_y

	# @partial(jax.jit, static_argnums=(0,))
	def compute_alpha_d(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_min, x_max, y_min, y_max):
	 
		##############computing xi-xj

		wc_alpha_agent = jnp.dot(self.A_fc, primal_sol_x.T).T
		ws_alpha_agent = jnp.dot(self.A_fc, primal_sol_y.T).T

		alpha_agent = jnp.arctan2(ws_alpha_agent, wc_alpha_agent )

		r_agent = jnp.sqrt((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+self.epsilon)
		d_agent_temp = r_agent
  
		d_agent = jnp.maximum(jnp.ones((self.num_batch, self.num_con*(self.num))), d_agent_temp )

		res_x_agent = wc_alpha_agent-(self.a_agent)*d_agent*jnp.cos(alpha_agent)
		res_y_agent = ws_alpha_agent-(self.a_agent)*d_agent*jnp.sin(alpha_agent)
  
		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num_batch, self.num)), -x_min*jnp.ones((self.num_batch, self.num))))
		x_max_vec = jnp.tile(x_max_temp, (1, self.num_agent)  )

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num_batch, self.num)), -y_min*jnp.ones((self.num_batch, self.num))))
		y_max_vec = jnp.tile(y_max_temp, (1, self.num_agent)  )
		
		b_bounds_x = x_max_vec
		b_bounds_y = y_max_vec
  
		s_bounds_x = jnp.maximum( jnp.zeros((self.num_batch, 2*self.num*self.num_agent )), - jnp.dot(self.A_bounds, primal_sol_x.T).T+b_bounds_x  )
		s_bounds_y = jnp.maximum( jnp.zeros((self.num_batch, 2*self.num*self.num_agent )), - jnp.dot(self.A_bounds, primal_sol_y.T).T+b_bounds_y  )

		res_bounds_x = jnp.dot(self.A_bounds, primal_sol_x.T).T-b_bounds_x+s_bounds_x
		res_bounds_y = jnp.dot(self.A_bounds, primal_sol_y.T).T-b_bounds_y+s_bounds_y	

		#######################################################
  
		lamda_x = lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, res_x_agent.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_x.T).T
		lamda_y = lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, res_y_agent.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_y.T).T

		primal_residual = jnp.linalg.norm(res_x_agent, axis = 1)+jnp.linalg.norm(res_y_agent, axis = 1)\
  						 +jnp.linalg.norm(res_bounds_x, axis = 1)+jnp.linalg.norm(res_bounds_y, axis = 1)
		
		return alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, s_bounds_x, s_bounds_y
	
	@partial(jax.jit, static_argnums=(0,))
	def custom_forward(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, state_x, state_y, x_min, x_max, y_min, y_max, c_x_pred, c_y_pred):
	 
		b_eq_x, b_eq_y = self.compute_boundary_vec_batch(state_x, state_y)

		def scan_fun(carry, idx):

			primal_sol_x_prev, primal_sol_y_prev, lamda_x_prev, lamda_y_prev = carry
		
			alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, s_bounds_x, s_bounds_y = self.compute_alpha_d(primal_sol_x_prev, primal_sol_y_prev, lamda_x_prev, lamda_y_prev, x_min, x_max, y_min, y_max)
	 
			primal_sol_x, primal_sol_y = self.compute_x(d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, c_x_pred, c_y_pred)
   
			primal_sol = jnp.hstack(( primal_sol_x, primal_sol_y))
			primal_sol_prev = jnp.hstack(( primal_sol_x_prev, primal_sol_y_prev))
   
			lamda_prev = jnp.hstack(( lamda_x_prev, lamda_y_prev))
			lamda = jnp.hstack(( lamda_x, lamda_y))
		
			fixed_point_residual = jnp.linalg.norm(primal_sol_prev-primal_sol, axis=1) + jnp.linalg.norm(lamda_prev-lamda, axis=1)

			return (primal_sol_x, primal_sol_y, lamda_x, lamda_y), (primal_residual, fixed_point_residual)


		(primal_sol_x, primal_sol_y, lamda_x, lamda_y), (res_primal_stack, res_fixed_point_stack) = jax.lax.scan(scan_fun, (primal_sol_x, primal_sol_y, lamda_x, lamda_y), jnp.arange(self.maxiter_1))
		accumulated_res_primal = jnp.sum(res_primal_stack, axis = 0)/self.maxiter_1
		accumulated_res_fixed_point = jnp.sum(res_fixed_point_stack, axis = 0)/self.maxiter_1	
  
		return primal_sol_x, primal_sol_y, lamda_x, lamda_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack 
	