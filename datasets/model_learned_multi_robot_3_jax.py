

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



def nudge(x, eps = 1e-4):
	nudge = (jnp.abs(x) < eps) * eps
	x = x + nudge
	return x


class learned_multi_agent_optim_main_sf():

	def __init__(self, num_agent, num_batch):
		super(learned_multi_agent_optim_main_sf, self).__init__()

		self.num_agent = num_agent
		self.num_batch = num_batch
		self.num_con = int(scipy.special.binom(self.num_agent,2))
		self.a_agent = 0.40 # crazy fly dimensions
		self.b_agent = 0.80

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
		self.weight_smoothness = 20
		self.rho_projection = 1.0
		
		self.v_max = 3.0
		self.v_min = 0.01

		self.a_max = 5.0
  
		#################################################
		self.maxiter = 200

		self.A_projection  = jnp.eye(self.nvar*self.num_agent)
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
		self.Q_tilda_inv_init_x, self.Q_tilda_inv_init_y, self.Q_tilda_inv_init_z = self.get_Q_tilde_inv_init(Q_x, Q_y, Q_z, A_fc, A_eq_x, A_eq_y, A_eq_z)
		self.compute_boundary_vec_batch = (vmap(self.compute_boundary_vec_single, in_axes = (0, 0, 0)  ))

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
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( self.rho_projection*self.A_projection + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds), A_eq_x.T)  ), 
									 np.hstack((A_eq_x, np.zeros((np.shape(A_eq_x)[0], np.shape(A_eq_x)[0])))))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( self.rho_projection*self.A_projection + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds), A_eq_y.T)), 
									 np.hstack((A_eq_y, np.zeros((np.shape(A_eq_y)[0], np.shape(A_eq_y)[0])))))))	
  
		Q_tilda_inv_z = np.linalg.inv(np.vstack((np.hstack(( self.rho_projection*self.A_projection + self.rho_agent*np.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds), A_eq_z.T)), 
									 np.hstack((A_eq_z, np.zeros((np.shape(A_eq_z)[0], np.shape(A_eq_z)[0])))))))
  	
		return Q_tilda_inv_x, Q_tilda_inv_y, Q_tilda_inv_z
	

	def get_Q_tilde_inv_init(self, Q_x, Q_y, Q_z, A_fc, A_eq_x, A_eq_y, A_eq_z):
	 
		Q_tilda_inv_x = np.linalg.inv(np.vstack((np.hstack(( self.A_projection , A_eq_x.T)  ), 
									 np.hstack((A_eq_x, np.zeros(( np.shape(A_eq_x)[0], np.shape(A_eq_x)[0]))  )))))	
  
		Q_tilda_inv_y = np.linalg.inv(np.vstack((np.hstack(( self.A_projection , A_eq_y.T)), 
									 np.hstack((A_eq_y, np.zeros(( np.shape(A_eq_y)[0], np.shape(A_eq_y)[0]))   )))))	
  
		Q_tilda_inv_z = np.linalg.inv(np.vstack((np.hstack(( self.A_projection , A_eq_z.T)), 
									 np.hstack((A_eq_y, np.zeros(( np.shape(A_eq_z)[0], np.shape(A_eq_z)[0]))   )))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y, Q_tilda_inv_z
	
	@partial(jit, static_argnums=(0,))
	def qp_layer_init(self, b_eq_x_init, b_eq_y_init, b_eq_z_init, c_x_guess, c_y_guess, c_z_guess):

		lincost_x = jnp.zeros((self.num_batch, self.nvar*self.num_agent  ))-jnp.dot(self.A_projection.T, c_x_guess.T).T
		lincost_y = jnp.zeros((self.num_batch, self.nvar*self.num_agent  ))-jnp.dot(self.A_projection.T, c_y_guess.T).T
		lincost_z = jnp.zeros((self.num_batch, self.nvar*self.num_agent  ))-jnp.dot(self.A_projection.T, c_z_guess.T).T
					
		sol_x = jnp.dot(self.Q_tilda_inv_init_x, jnp.hstack([-lincost_x, b_eq_x_init]).T).T
		sol_y = jnp.dot(self.Q_tilda_inv_init_y, jnp.hstack([-lincost_y, b_eq_y_init]).T).T
		sol_z = jnp.dot(self.Q_tilda_inv_init_z, jnp.hstack([-lincost_z, b_eq_z_init]).T).T

		primal_sol_x = sol_x[:, 0:self.nvar*self.num_agent]
		primal_sol_y = sol_y[:, 0:self.nvar*self.num_agent]
		primal_sol_z = sol_z[:, 0:self.nvar*self.num_agent]

		return primal_sol_x, primal_sol_y, primal_sol_z


	@partial(jit, static_argnums=(0,))
	def compute_boundary_vec_single(self, state_x, state_y, state_z ):
	
		b_eq_x = state_x.reshape(6, self.num_agent).T 
		b_eq_y = state_y.reshape(6, self.num_agent).T 
		b_eq_z = state_z.reshape(6, self.num_agent).T 
  

		b_eq_x = b_eq_x.reshape(self.num_agent*6)
		b_eq_y = b_eq_y.reshape(self.num_agent*6)
		b_eq_z = b_eq_z.reshape(self.num_agent*6)

		return b_eq_x, b_eq_y, b_eq_z

	@partial(jit, static_argnums=(0,))	
	def compute_x(self, d_agent, alpha_agent, beta_agent, lamda_x, lamda_y, lamda_z, b_eq_x, b_eq_y, b_eq_z, x_max, x_min, y_max, y_min, z_min, z_max, s_bounds_x, s_bounds_y, s_bounds_z, c_x_pred, c_y_pred, c_z_pred):

		b_agent_x = self.a_agent*d_agent*jnp.cos(alpha_agent)*jnp.sin(beta_agent)
		b_agent_y = self.a_agent*d_agent*jnp.sin(alpha_agent)*jnp.sin(beta_agent)
		b_agent_z = self.b_agent*d_agent*jnp.cos(beta_agent)
		
		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num_batch, self.num  )),  -x_min*jnp.ones((self.num_batch, self.num  ))       ))
		x_max_vec = jnp.tile(x_max_temp, (1, self.num_agent)  )

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num_batch, self.num  )),  -y_min*jnp.ones((self.num_batch, self.num  ))       ))
		y_max_vec = jnp.tile(y_max_temp, (1, self.num_agent)  )

		z_max_temp = jnp.hstack(( z_max*jnp.ones((self.num_batch, self.num  )),  -z_min*jnp.ones((self.num_batch, self.num  ))       ))
		z_max_vec = jnp.tile(z_max_temp, (1, self.num_agent)  )
		
		b_bounds_x = x_max_vec
		b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		b_bounds_y_aug = b_bounds_y-s_bounds_y
  
		b_bounds_z = z_max_vec
		b_bounds_z_aug = b_bounds_z-s_bounds_z
  
		lincost_x = -lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_x.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_x_aug.T).T-self.rho_projection*jnp.dot(self.A_projection.T, c_x_pred.T).T
		lincost_y = -lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_y.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_y_aug.T).T-self.rho_projection*jnp.dot(self.A_projection.T, c_y_pred.T).T
		lincost_z = -lamda_z-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_z.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_z_aug.T).T-self.rho_projection*jnp.dot(self.A_projection.T, c_z_pred.T).T
  	
		# print(jnp.shape(b))
   
		sol_x = jnp.dot(self.Q_tilda_inv_x, jnp.hstack(( -lincost_x, b_eq_x )).T).T
		sol_y = jnp.dot(self.Q_tilda_inv_y, jnp.hstack(( -lincost_y, b_eq_y )).T).T
		sol_z = jnp.dot(self.Q_tilda_inv_z, jnp.hstack(( -lincost_z, b_eq_z )).T).T
  
		################## from here
		primal_sol_x = sol_x[:, 0:self.num_agent*self.nvar]
		primal_sol_y = sol_y[:, 0:self.num_agent*self.nvar]
		primal_sol_z = sol_z[:, 0:self.num_agent*self.nvar]
 
		return primal_sol_x, primal_sol_y, primal_sol_z

	@partial(jit, static_argnums=(0,))		
	def compute_alpha_d(self, primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z, x_min, x_max, y_min, y_max, z_min, z_max):
	 
		##############computing xi-xj

		wc_alpha_agent = jnp.dot(self.A_fc, primal_sol_x.T).T ### xi-xj
		ws_alpha_agent = jnp.dot(self.A_fc, primal_sol_y.T).T ### yi-yj
		alpha_agent = jnp.arctan2(ws_alpha_agent, wc_alpha_agent)
		# alpha_agent = jnp.arctan2(ws_alpha_agent, nudge(wc_alpha_agent))
  
		wc_beta_agent = jnp.dot(self.A_fc, primal_sol_z.T).T ### zi-zj

		r_agent = jnp.sqrt((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+(wc_beta_agent**2/self.b_agent**2)+self.epsilon )
		# r_agent = jnp.sqrt(nudge((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+(wc_beta_agent**2/self.b_agent**2)))
		beta_agent = jnp.arccos(wc_beta_agent/(self.b_agent*r_agent))
		# beta_agent = jnp.arccos(jnp.clip(wc_beta_agent/(self.b_agent*r_agent), min=-1, max=1))
  
		d_agent_temp = r_agent
		d_agent = jnp.maximum(jnp.ones((self.num_batch, self.num_con*(self.num) )), d_agent_temp )
	
		res_x_agent = wc_alpha_agent-(self.a_agent)*d_agent*jnp.cos(alpha_agent)*jnp.sin(beta_agent)
		res_y_agent = ws_alpha_agent-(self.a_agent)*d_agent*jnp.sin(alpha_agent)*jnp.sin(beta_agent)
		res_z_agent = wc_beta_agent-(self.b_agent)*d_agent*jnp.cos(beta_agent)

		##################################################### For workspace bounds
  
		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num_batch, self.num  )),  -x_min*jnp.ones((self.num_batch, self.num  ))       ))
		x_max_vec = jnp.tile(x_max_temp, (1, self.num_agent)  )

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num_batch, self.num  )),  -y_min*jnp.ones((self.num_batch, self.num  ))       ))
		y_max_vec = jnp.tile(y_max_temp, (1, self.num_agent)  )

		z_max_temp = jnp.hstack(( z_max*jnp.ones((self.num_batch, self.num  )),  -z_min*jnp.ones((self.num_batch, self.num  ))       ))
		z_max_vec = jnp.tile(z_max_temp, (1, self.num_agent)  )

		b_bounds_x = x_max_vec
		b_bounds_y = y_max_vec
		b_bounds_z = z_max_vec
		
		s_bounds_x = jnp.maximum(jnp.zeros(( self.num_batch, 2*self.num*self.num_agent )), -jnp.dot(self.A_bounds, primal_sol_x.T).T+b_bounds_x  )
		s_bounds_y = jnp.maximum(jnp.zeros(( self.num_batch, 2*self.num*self.num_agent )), -jnp.dot(self.A_bounds, primal_sol_y.T).T+b_bounds_y  )
		s_bounds_z = jnp.maximum(jnp.zeros(( self.num_batch, 2*self.num*self.num_agent )), -jnp.dot(self.A_bounds, primal_sol_z.T).T+b_bounds_z  )

		res_bounds_x = jnp.dot(self.A_bounds, primal_sol_x.T).T-b_bounds_x+s_bounds_x
		res_bounds_y = jnp.dot(self.A_bounds, primal_sol_y.T).T-b_bounds_y+s_bounds_y	
		res_bounds_z = jnp.dot(self.A_bounds, primal_sol_z.T).T-b_bounds_z+s_bounds_z	

		#######################################################
  
		lamda_x = lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, res_x_agent.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_x.T).T
		lamda_y = lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, res_y_agent.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_y.T).T
		lamda_z = lamda_z-self.rho_agent*jnp.dot(self.A_fc.T, res_z_agent.T).T-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_z.T).T
			
		primal_residual = jnp.linalg.norm(res_x_agent, axis = 1)+jnp.linalg.norm(res_y_agent, axis = 1)+jnp.linalg.norm(res_z_agent, axis = 1)\
  						 +jnp.linalg.norm(res_bounds_x, axis = 1)+jnp.linalg.norm(res_bounds_y, axis = 1)+jnp.linalg.norm(res_bounds_z, axis = 1)
			
		# primal_residual = jnp.sum(jnp.abs(res_x_agent), axis = 1)+jnp.sum(jnp.abs(res_y_agent), axis = 1)+jnp.sum(jnp.abs(res_z_agent), axis = 1)\
  		# 				 +jnp.sum(jnp.abs(res_bounds_x), axis = 1)+jnp.sum(jnp.abs(res_bounds_y), axis = 1)+jnp.sum(jnp.abs(res_bounds_z), axis = 1)

		return alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, primal_residual, s_bounds_x, s_bounds_y, s_bounds_z
	
	
	@partial(jit, static_argnums=(0,))
	def solve(self, primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z, state_x, state_y, state_z, x_min, x_max, y_min, y_max, z_min, z_max, c_x_pred, c_y_pred, c_z_pred):
		
		b_eq_x, b_eq_y, b_eq_z = self.compute_boundary_vec_batch(state_x, state_y, state_z)

		def lax_solve(carry, idx):
			
			primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z = carry	

			primal_sol_x_prev = primal_sol_x  
			primal_sol_y_prev = primal_sol_y 
			primal_sol_z_prev = primal_sol_z 
   
			lamda_x_prev = lamda_x 
			lamda_y_prev = lamda_y 
			lamda_z_prev = lamda_z 
	  
			alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, primal_residual, s_bounds_x, s_bounds_y, s_bounds_z = self.compute_alpha_d(primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z, x_min, x_max, y_min, y_max, z_min, z_max)
			primal_sol_x, primal_sol_y, primal_sol_z = self.compute_x(d_agent, alpha_agent, beta_agent, lamda_x, lamda_y, lamda_z, b_eq_x, b_eq_y, b_eq_z, x_max, x_min, y_max, y_min, z_min, z_max, s_bounds_x, s_bounds_y, s_bounds_z, c_x_pred, c_y_pred, c_z_pred)
	 
			res = primal_residual 
   
			dual_residual = jnp.linalg.norm( primal_sol_x_prev-primal_sol_x, axis = 1  )+jnp.linalg.norm( primal_sol_y_prev-primal_sol_y, axis = 1  )+jnp.linalg.norm( primal_sol_z_prev-primal_sol_z, axis = 1  )\
						   +jnp.linalg.norm(lamda_x_prev-lamda_x, axis = 1)+jnp.linalg.norm(lamda_y_prev-lamda_y, axis = 1)+jnp.linalg.norm(lamda_z_prev-lamda_z, axis = 1)
   
			# dual_residual = jnp.sum(jnp.abs(primal_sol_x_prev-primal_sol_x), axis = 1  )+jnp.sum(jnp.abs(primal_sol_y_prev-primal_sol_y), axis = 1  )+jnp.sum(jnp.abs(primal_sol_z_prev-primal_sol_z), axis = 1  )\
			# 			   +jnp.sum(jnp.abs(lamda_x_prev-lamda_x), axis = 1)+jnp.sum(jnp.abs(lamda_y_prev-lamda_y), axis = 1)+jnp.sum(jnp.abs(lamda_z_prev-lamda_z), axis = 1)

			return (primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z), (res, dual_residual)
		 
		carry_init = (primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z)
		carry_final, res_tot = lax.scan(lax_solve, carry_init, jnp.arange(self.maxiter))

		primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z = carry_final 
		res_primal_stack, res_fixed_point_stack = res_tot

		# carry = carry_init
		# res_stack, dual_stack = [], []
		# for i in range(self.maxiter):
		# 	carry, (res, dual_residual) = lax_solve(carry, i)
		# 	res_stack.append(res)
		# 	dual_stack.append(dual_residual)

		# res_primal_stack = jnp.stack(res_stack)
		# res_fixed_point_stack = jnp.stack(dual_stack)


		accumulated_res_primal = jnp.sum(res_primal_stack, axis = 0)/self.maxiter
		accumulated_res_fixed_point = jnp.sum(res_fixed_point_stack, axis = 0)/self.maxiter

		return primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack

