import  jax
import jax.numpy as jnp


import math
import torch as th
import numpy as np
import torch
from torch import Tensor
import torch.nn as nn 
import torch.nn.functional as F
import scipy

# Reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.set_default_dtype(torch.float32)
# torch.set_default_dtype(torch.float64)

# GPU Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CrossAttentionMLP(nn.Module):
	"""
	MLP with cross-attention where x1 attends to x2 and vice versa (different dimensions)
	"""
	def __init__(self, input_dim1, input_dim2, hidden_dim, output_dim, attention_dim=64):
		super().__init__()
		self.input_dim1 = input_dim1
		self.input_dim2 = input_dim2
		self.attention_dim = attention_dim
		
		# Projection layers for inputs
		self.proj_x1 = nn.Linear(input_dim1, attention_dim)
		self.proj_x2 = nn.Linear(input_dim2, attention_dim)
		
		# Cross-attention layers for x1 -> x2
		self.query1 = nn.Linear(attention_dim, attention_dim)
		self.key2 = nn.Linear(attention_dim, attention_dim)
		self.value2 = nn.Linear(attention_dim, attention_dim)
		
		# Cross-attention layers for x2 -> x1
		self.query2 = nn.Linear(attention_dim, attention_dim)
		self.key1 = nn.Linear(attention_dim, attention_dim)
		self.value1 = nn.Linear(attention_dim, attention_dim)
		
		# MLP layers
		self.mlp = nn.Sequential(
			nn.Linear(attention_dim * 2, hidden_dim),
			nn.ReLU(),
			nn.Linear(hidden_dim, hidden_dim),
			nn.ReLU(),
			nn.Linear(hidden_dim, output_dim)
		)
	
	def forward(self, x):
		x1, x2 = torch.split(x, (self.input_dim1, self.input_dim2), dim=1)
		# Project inputs to same dimension
		proj_x1 = self.proj_x1(x1)  # [batch_size, attention_dim]
		proj_x2 = self.proj_x2(x2)  # [batch_size, attention_dim]
		
		# x1 attends to x2
		Q1 = self.query1(proj_x1)    # [batch_size, attention_dim]
		K2 = self.key2(proj_x2)      # [batch_size, attention_dim]
		V2 = self.value2(proj_x2)    # [batch_size, attention_dim]
		
		scores1 = torch.sum(Q1 * K2, dim=1, keepdim=True) / math.sqrt(self.attention_dim)
		attention_weights1 = torch.sigmoid(scores1)
		attended_x1 = attention_weights1 * V2
		
		# x2 attends to x1
		Q2 = self.query2(proj_x2)    # [batch_size, attention_dim]
		K1 = self.key1(proj_x1)      # [batch_size, attention_dim]
		V1 = self.value1(proj_x1)    # [batch_size, attention_dim]
		
		scores2 = torch.sum(Q2 * K1, dim=1, keepdim=True) / math.sqrt(self.attention_dim)
		attention_weights2 = torch.sigmoid(scores2)
		attended_x2 = attention_weights2 * V1
		
		# Combine attended representations
		x_combined = torch.cat([attended_x1, attended_x2], dim=1)
		
		# Pass through MLP
		output = self.mlp(x_combined)
		return output#, (attention_weights1, attention_weights2)




class ObsEncoder(th.nn.Module):
	def __init__(self, nf=4):
		super().__init__()
		self.encoder = th.nn.Sequential(
			th.nn.ConvTranspose2d(2, nf*8, (1, 5), (1, 6), bias=False),
			th.nn.BatchNorm2d(nf*8),
			th.nn.LeakyReLU(0.2, True),

			th.nn.Conv2d(nf*8, nf*4, (16+1, 11), 1, (8, 5), bias=False),
			th.nn.BatchNorm2d(nf*4),
			th.nn.LeakyReLU(0.2, inplace=True),

			th.nn.Conv2d(nf*4, 2, (16+1, 11), 1, (8, 5), bias=False)
		)
	def forward(self, obs):
		return self.encoder(obs)
	
	
class Flow(th.nn.Module):
	def __init__(self, in_chan: int = 2, h: int = 64):
		super().__init__()
		nef = h 
		self.net1 = th.nn.Sequential(
			th.nn.Conv2d(2*in_chan+1, nef, (16+1, 11), 1, (8, 5), bias=False),
			th.nn.BatchNorm2d(nef),
			th.nn.LeakyReLU(0.2, inplace=True)
		)
		
		self.net2 = th.nn.Sequential(
			th.nn.Conv2d(nef+1, nef, (16+1, 11), 1, (8, 5), bias=False),
			th.nn.BatchNorm2d(nef),
			th.nn.LeakyReLU(0.2, inplace=True)
		)
		
		self.net3 = th.nn.Sequential(
			th.nn.Conv2d(nef+1, nef, (16+1, 11), 1, (8, 5), bias=False),
			th.nn.BatchNorm2d(nef),
			th.nn.LeakyReLU(0.2, inplace=True)
		)
		
		self.net4 = th.nn.Sequential(
			th.nn.Conv2d(nef+1, nef, (16+1, 11), 1, (8, 5), bias=False),
			th.nn.BatchNorm2d(nef),
			th.nn.LeakyReLU(0.2, inplace=True)
		)

		self.out = th.nn.Conv2d(nef+1, 2, (16+1, 11), 1, (8, 5), bias=False)
		self.obs_encoder = ObsEncoder(nf=4)

	def forward(self, x_t: Tensor, obs: Tensor, t: Tensor) -> Tensor:
		cond = self.obs_encoder(obs)
		x_t = self.net1(th.cat([x_t, cond, t * th.ones_like(x_t[:, :1])], dim=1))
		x_t = self.net2(th.cat([x_t, t * th.ones_like(x_t[:, :1])], dim=1))
		x_t = self.net3(th.cat([x_t, t * th.ones_like(x_t[:, :1])], dim=1))
		x_t = self.net4(th.cat([x_t, t * th.ones_like(x_t[:, :1])], dim=1))
		x_t = self.out(th.cat([x_t, t * th.ones_like(x_t[:, :1])], dim=1))
		return x_t
	
	def step(self, x_t: Tensor, cond: Tensor, t_start: Tensor, t_end: Tensor) -> Tensor:
		t_start = t_start.reshape(1, 1, 1, 1).expand(x_t.shape[0], 1, 1, 1)
		return x_t + (t_end - t_start) * self(
			x_t + self(x_t, cond, t_start) * (t_end - t_start) / 2,
			cond,
			t_start + (t_end - t_start) / 2
		)

class PointNet(nn.Module):
	def __init__(self, inp_channel, emb_dims, output_channels=20):
		super(PointNet, self).__init__()
		self.conv1 = nn.Conv1d(inp_channel, 64, kernel_size=1, bias=False) # input_channel = 3
		self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
		self.conv3 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
		self.conv4 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
		self.conv5 = nn.Conv1d(128, emb_dims, kernel_size=1, bias=False)
		self.bn1 = nn.BatchNorm1d(64)
		self.bn2 = nn.BatchNorm1d(64)
		self.bn3 = nn.BatchNorm1d(64)
		self.bn4 = nn.BatchNorm1d(128)
		self.bn5 = nn.BatchNorm1d(emb_dims)
		self.linear1 = nn.Linear(emb_dims, 256, bias=False)
		self.bn6 = nn.BatchNorm1d(256)
		self.dp1 = nn.Dropout()
		self.linear2 = nn.Linear(256, output_channels)
	
	def forward(self, x):
		x = F.relu(self.bn1(self.conv1(x)))
		x = F.relu(self.bn2(self.conv2(x)))
		x = F.relu(self.bn3(self.conv3(x)))
		x = F.relu(self.bn4(self.conv4(x)))
		x = F.relu(self.bn5(self.conv5(x)))
		x = F.adaptive_max_pool1d(x, 1).squeeze(dim=-1)
		x = F.relu(self.bn6(self.linear1(x)))
		x = self.dp1(x)
		x = self.linear2(x)
		return x


# MLP
class MLP(nn.Module):
	def __init__(self, inp_dim, hidden_dim, out_dim):
		super(MLP, self).__init__()

		self.mlp = nn.Sequential(
			nn.Linear(inp_dim, hidden_dim),
			nn.BatchNorm1d(hidden_dim),
			nn.LeakyReLU(0.2, inplace=True),
			# nn.ReLU(),

			nn.Linear(hidden_dim, hidden_dim),
			nn.BatchNorm1d(hidden_dim),
			nn.LeakyReLU(0.2, inplace=True),
			# nn.ReLU(),

			nn.Linear(hidden_dim, 256),
			nn.BatchNorm1d(256),
			nn.LeakyReLU(0.2, inplace=True),
			# nn.Tanh(),

			nn.Linear(256, out_dim),
		)
	
	def forward(self, x):
		out = self.mlp(x)
		return out



class learned_multi_agent_optim(nn.Module):
	
	def __init__(self, P, Pdot, Pddot, point_net, num_batch, num_agent, min_inp, max_inp, inp_mean, inp_std, mlp):
		super(learned_multi_agent_optim, self).__init__()
		
		# BayesMLP
		
		self.point_net = point_net 
		self.mlp = mlp
		#self.mlp_2 = mlp_2
  
		self.min_inp = min_inp 
		self.max_inp = max_inp 

		# Normalizing Constants
		self.inp_mean = inp_mean
		self.inp_std = inp_std
		self.num_batch = num_batch
		self.num_agent = num_agent
		self.num_con = int(scipy.special.binom(self.num_agent,2))

		# P Matrices
		self.P = P.to(device)
		self.Pdot = Pdot.to(device)
		self.Pddot = Pddot.to(device)

		# No. of Variables per agent
		self.nvar = P.size(dim = 1)
		self.num = P.size(dim = 0)
		self.num_batch = num_batch

		# self.A_via_points = self.P[49].reshape(1, self.nvar)
	
		self.a_agent = 0.4
		self.b_agent = 0.80
  

		self.v_max = 3.0
		self.v_min = 0.01

		self.a_max = 5.0
		
		# Parameters
		self.rho_agent = 1.0
		self.rho_ineq = 1.0
		self.rho_bounds = 1.0
		self.rho_ell = 1.0
		self.rho_projection = 1.00
		t_fin = 5
		self.weight_smoothness = 2.5

		self.maxiter_1 = 225
		self.maxiter_2 = 1
		self.tot_time = torch.linspace(0, t_fin, self.num, device=device)

		######## computing all the necessary matrices

		# Q = self.get_Q()
		# self.Q = Q

		self.A_projection  = torch.eye(self.nvar*self.num_agent, device = device)
  
  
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
  
		# Q_tilda_inv_init = self.get_Q_tilde_inv_init(A_eq_init)
		# self.Q_tilda_inv_init = Q_tilda_inv_init

		# Q_tilda_inv = self.get_Q_tilde_inv(A_fc, A_eq)
		# self.Q_tilda_inv = Q_tilda_inv
  
		self.Q_tilda_inv_x, self.Q_tilda_inv_y  = self.get_Q_tilde_inv(self.Q_x, self.Q_y, self.A_fc, self.A_eq_x, self.A_eq_y)
		self.Q_tilda_inv_init_x, self.Q_tilda_inv_init_y = self.get_Q_tilde_inv_init(self.Q_x, self.Q_y, self.A_fc, self.A_eq_x, self.A_eq_y)
		

		self.A_acc_mat = self.get_A_acc_mat()
		
		self.compute_boundary_vec_batch = torch.vmap(self.compute_boundary_vec_single, in_dims = (0, 0 )  )

		self.epsilon = 0.000001
		self.rcl_loss = nn.MSELoss()
		
	

	def get_A_acc_mat(self):

		A_acc_mat = torch.kron(torch.eye(self.num_agent, device = device), self.Pddot) ################### smoothness cost of all agents stacked up

		return A_acc_mat
  
			
	def get_A_bounds(self):
	 
		A_bounds_single_agent = torch.vstack(( self.P, -self.P    ))

		return torch.kron(torch.eye(self.num_agent, device = device), A_bounds_single_agent ), A_bounds_single_agent
 
  
	def get_A_fc(self):

		def get_A_r(i):
			tmp = torch.hstack((torch.zeros((i, self.num_agent-i), device = device), -torch.eye(i, device = device)) )
			tmp[:,self.num_agent-i-1]=1
			return tmp

		tmp = torch.vstack([get_A_r(i) for i in torch.arange(self.num_agent-1, 0, -1)])

		return torch.kron(tmp, self.P)

	def get_A_eq(self):

		return torch.kron(torch.eye(self.num_agent, device = device), torch.vstack([self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1] ]))


	
 
	def get_A_eq_init(self):

		return torch.kron(torch.eye(self.num_agent, device = device), torch.vstack([self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1] ] ))


	def get_Q_x(self):

		Q = torch.kron(torch.eye(self.num_agent, device = device), self.weight_smoothness*torch.mm(self.Pddot.T, self.Pddot)      ) ################### smoothness cost and desired velocity cost of all agents stacked up

		return Q


	def get_Q_y(self):

		Q = torch.kron(torch.eye(self.num_agent, device = device), self.weight_smoothness*torch.mm(self.Pddot.T, self.Pddot)      ) ################### smoothness cost and lane merging cost of all agents stacked up

		return Q


	def get_Q_tilde_inv(self, Q_x, Q_y, A_fc, A_eq_x, A_eq_y):
	 
		Q_tilda_inv_x = torch.linalg.inv(torch.vstack((torch.hstack(( self.rho_projection*self.A_projection + self.rho_agent*torch.mm(A_fc.T, A_fc)+self.rho_bounds*torch.mm(self.A_bounds.T, self.A_bounds), A_eq_x.T)  ), 
									 torch.hstack((A_eq_x, torch.zeros(( A_eq_x.size(dim = 0), A_eq_x.size(dim = 0)  ), device = device)  )))))	
  
		Q_tilda_inv_y = torch.linalg.inv(torch.vstack((torch.hstack(( self.rho_projection*self.A_projection + self.rho_agent*torch.mm(A_fc.T, A_fc)+self.rho_bounds*torch.mm(self.A_bounds.T, self.A_bounds), A_eq_y.T)), 
									 torch.hstack((A_eq_y, torch.zeros(( A_eq_y.size(dim = 0), A_eq_y.size(dim = 0)   ), device = device)   )))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y


	def get_Q_tilde_inv_init(self, Q_x, Q_y, A_fc, A_eq_x, A_eq_y):
	 
		Q_tilda_inv_x = torch.linalg.inv(torch.vstack((torch.hstack(( self.A_projection , A_eq_x.T)  ), 
									 torch.hstack((A_eq_x, torch.zeros(( A_eq_x.size(dim = 0), A_eq_x.size(dim = 0)  ), device = device)  )))))	
  
		Q_tilda_inv_y = torch.linalg.inv(torch.vstack((torch.hstack(( self.A_projection , A_eq_y.T)), 
									 torch.hstack((A_eq_y, torch.zeros(( A_eq_y.size(dim = 0), A_eq_y.size(dim = 0)   ), device = device)   )))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y


	def qp_layer_init(self, b_eq_x_init, b_eq_y_init, c_x_guess, c_y_guess):

		lincost_x = torch.zeros((self.num_batch, self.nvar*self.num_agent  ), device = device)-torch.mm(self.A_projection.T, c_x_guess.T).T
		lincost_y = torch.zeros((self.num_batch, self.nvar*self.num_agent  ), device = device)-torch.mm(self.A_projection.T, c_y_guess.T).T
		
					
		sol_x = torch.mm(self.Q_tilda_inv_init_x, torch.hstack([-lincost_x, b_eq_x_init]).T).T
		sol_y = torch.mm(self.Q_tilda_inv_init_y, torch.hstack([-lincost_y, b_eq_y_init]).T).T
		
		primal_sol_x = sol_x[:, 0:self.nvar*self.num_agent]
		primal_sol_y = sol_y[:, 0:self.nvar*self.num_agent]

		return primal_sol_x, primal_sol_y


	def compute_boundary_vec_single(self, state_x, state_y):

		b_eq_x = state_x.reshape(6, self.num_agent).T
		b_eq_y = state_y.reshape(6, self.num_agent).T 
		

		b_eq_x = b_eq_x.reshape(self.num_agent*(6))
		b_eq_y = b_eq_y.reshape(self.num_agent*(6))

		return b_eq_x, b_eq_y
	

	def compute_x(self, d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, c_x_pred, c_y_pred):

		b_agent_x = self.a_agent*d_agent*torch.cos(alpha_agent)
		b_agent_y = self.a_agent*d_agent*torch.sin(alpha_agent)
		
		x_max_temp = torch.hstack(( x_max*torch.ones((self.num_batch, self.num  ), device = device),  -x_min*torch.ones((self.num_batch, self.num  ), device = device)       ))
		x_max_vec = torch.tile(x_max_temp, (1, self.num_agent)  )

		y_max_temp = torch.hstack(( y_max*torch.ones((self.num_batch, self.num  ), device = device),  -y_min*torch.ones((self.num_batch, self.num  ), device = device)       ))
		y_max_vec = torch.tile(y_max_temp, (1, self.num_agent)  )

		
		b_bounds_x = x_max_vec
		b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		b_bounds_y_aug = b_bounds_y-s_bounds_y
  
		
		
 	
		lincost_x = -lamda_x-self.rho_agent*torch.mm(self.A_fc.T, b_agent_x.T).T-self.rho_bounds*torch.mm(self.A_bounds.T, b_bounds_x_aug.T).T-self.rho_projection*torch.mm(self.A_projection.T, c_x_pred.T).T
		lincost_y = -lamda_y-self.rho_agent*torch.mm(self.A_fc.T, b_agent_y.T).T-self.rho_bounds*torch.mm(self.A_bounds.T, b_bounds_y_aug.T).T-self.rho_projection*torch.mm(self.A_projection.T, c_y_pred.T).T
  	
		# print(jnp.shape(b))
   
		sol_x = torch.mm(self.Q_tilda_inv_x, torch.hstack(( -lincost_x, b_eq_x )).T).T
		sol_y = torch.mm(self.Q_tilda_inv_y, torch.hstack(( -lincost_y, b_eq_y )).T).T
  

		################## from here
		primal_sol_x = sol_x[:, 0:self.num_agent*self.nvar]
		primal_sol_y = sol_y[:, 0:self.num_agent*self.nvar]
		
  
		# s_bounds_x = torch.maximum( torch.zeros(( self.num_batch, 2*self.num*self.num_agent ), device = device), -torch.mm(self.A_bounds, primal_sol_x.T).T+b_bounds_x  )
  
		# s_bounds_y = torch.maximum( torch.zeros(( self.num_batch, 2*self.num*self.num_agent ), device = device), -torch.mm(self.A_bounds, primal_sol_y.T).T+b_bounds_y  )
		

		# res_bounds_x = torch.mm(self.A_bounds, primal_sol_x.T).T-b_bounds_x+s_bounds_x
		# res_bounds_y = torch.mm(self.A_bounds, primal_sol_y.T).T-b_bounds_y+s_bounds_y	

 
		return primal_sol_x, primal_sol_y

 
	def compute_alpha_d(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_min, x_max, y_min, y_max):

		##############computing xi-xj

		wc_alpha_agent = torch.mm(self.A_fc, primal_sol_x.T).T ### xi-xj
		ws_alpha_agent = torch.mm(self.A_fc, primal_sol_y.T).T ### yi-yj
		alpha_agent = torch.arctan2(ws_alpha_agent, wc_alpha_agent )

		r_agent = torch.sqrt((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+self.epsilon)

		# c_1_d_agent = 1.0*self.a_agent**2*torch.sin(beta_agent)**2 - 1.0*self.b_agent**2*torch.sin(beta_agent)**2 + 1.0*self.b_agent**2
		# c_2_d_agent = 1.0*self.a_agent*wc_alpha_agent*torch.sin(beta_agent)*torch.cos(alpha_agent) + 1.0*self.a_agent*ws_alpha_agent*torch.sin(alpha_agent)*torch.sin(beta_agent) + 1.0*self.b_agent*wc_beta_agent*torch.cos(beta_agent)

		# d_agent_temp = c_2_d_agent/c_1_d_agent
  
		d_agent_temp = r_agent
  
		d_agent = torch.maximum(torch.ones((self.num_batch, self.num_con*(self.num) ), device = device), d_agent_temp )


		# wc_alpha_agent = torch.mm(self.A_fc, primal_sol_x.T).T ### xi-xj
		# ############computing yi-yj
		# ws_alpha_agent = torch.mm(self.A_fc, primal_sol_y.T).T ### yi-yj
		# alpha_agent = torch.arctan2(ws_alpha_agent* self.a_agent , wc_alpha_agent * self.b_agent )
		# # alpha_agent = jnp.clip(alpha_agent, -jnp.pi/4*jnp.ones((self.num_batch, self.num_con*self.num  )),  jnp.pi/4*jnp.ones((self.num_batch, self.num_con*self.num  ))  )
		# c_1_d_agent = 1.0 * self.rho_agent*(self.a_agent**2 * torch.cos(alpha_agent)**2 + self.b_agent**2 * torch.sin(alpha_agent)**2)
		# c_2_d_agent = 1.0 * self.rho_agent*(self.a_agent * wc_alpha_agent * torch.cos(alpha_agent) + self.b_agent * ws_alpha_agent * torch.sin(alpha_agent))
  		
		# d_agent_temp = c_2_d_agent/c_1_d_agent
		# d_agent = torch.maximum(torch.ones((self.num_batch, self.num_con*(self.num) )), d_agent_temp )
  

		res_x_agent = wc_alpha_agent-(self.a_agent)*d_agent*torch.cos(alpha_agent)
		res_y_agent = ws_alpha_agent-(self.a_agent)*d_agent*torch.sin(alpha_agent)
  
  
		##################################################### For workspace bounds
  
  
		x_max_temp = torch.hstack(( x_max*torch.ones((self.num_batch, self.num  ), device = device),  -x_min*torch.ones((self.num_batch, self.num  ), device = device)       ))
		x_max_vec = torch.tile(x_max_temp, (1, self.num_agent)  )

		y_max_temp = torch.hstack(( y_max*torch.ones((self.num_batch, self.num  ), device = device),  -y_min*torch.ones((self.num_batch, self.num  ), device = device)       ))
		y_max_vec = torch.tile(y_max_temp, (1, self.num_agent)  )


		
		b_bounds_x = x_max_vec
		
		b_bounds_y = y_max_vec
		
		
  
		s_bounds_x = torch.maximum( torch.zeros(( self.num_batch, 2*self.num*self.num_agent ), device = device), -torch.mm(self.A_bounds, primal_sol_x.T).T+b_bounds_x  )
  
		s_bounds_y = torch.maximum( torch.zeros(( self.num_batch, 2*self.num*self.num_agent ), device = device), -torch.mm(self.A_bounds, primal_sol_y.T).T+b_bounds_y  )
		

		res_bounds_x = torch.mm(self.A_bounds, primal_sol_x.T).T-b_bounds_x+s_bounds_x
		res_bounds_y = torch.mm(self.A_bounds, primal_sol_y.T).T-b_bounds_y+s_bounds_y	

		#######################################################
	
  
		lamda_x = lamda_x-self.rho_agent*torch.mm(self.A_fc.T, res_x_agent.T).T-self.rho_bounds*torch.mm(self.A_bounds.T, res_bounds_x.T).T
		lamda_y = lamda_y-self.rho_agent*torch.mm(self.A_fc.T, res_y_agent.T).T-self.rho_bounds*torch.mm(self.A_bounds.T, res_bounds_y.T).T

		primal_residual = torch.linalg.norm(res_x_agent, dim = 1)+torch.linalg.norm(res_y_agent, dim = 1)\
  						 +torch.linalg.norm(res_bounds_x, dim = 1)+torch.linalg.norm(res_bounds_y, dim = 1)
		
		return alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, s_bounds_x, s_bounds_y
	

	def custom_forward_1(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, state_x, state_y, x_min, x_max, y_min, y_max, res_primal, res_fixed_point, c_x_pred, c_y_pred):
	 

		b_eq_x, b_eq_y = self.compute_boundary_vec_batch(state_x, state_y)

	
		################################################################################################

		# res_primal = []
		# res_fixed_point = []

		for i in range(0, self.maxiter_1):
	  

			primal_sol_x_prev = primal_sol_x.clone()
			primal_sol_y_prev = primal_sol_y.clone()
			
			lamda_x_prev = lamda_x.clone()
			lamda_y_prev = lamda_y.clone()
   
		
			alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, s_bounds_x, s_bounds_y = self.compute_alpha_d(primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_min, x_max, y_min, y_max)
	 
			primal_sol_x, primal_sol_y = self.compute_x(d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, c_x_pred, c_y_pred)

			# primal_sol_prev_inp = torch.hstack(( primal_sol_x_prev, primal_sol_y_prev, primal_sol_z_prev))
			# primal_sol_inp = torch.hstack(( primal_sol_x, primal_sol_y, primal_sol_z))
   
			primal_sol = torch.hstack(( primal_sol_x, primal_sol_y))
			primal_sol_prev = torch.hstack(( primal_sol_x_prev, primal_sol_y_prev))
   
			lamda_prev = torch.hstack(( lamda_x_prev, lamda_y_prev))
			lamda = torch.hstack(( lamda_x, lamda_y))
		
			fixed_point_residual = torch.linalg.norm(primal_sol_prev-primal_sol, dim = 1)+torch.linalg.norm(lamda_prev-lamda, dim = 1)

			# fixed_point_residual = torch.linalg.norm(primal_sol_prev-primal_sol, dim = 1)+\
			# 					   torch.linalg.norm(lamda_x_prev-lamda_x, dim = 1)+torch.linalg.norm(lamda_y_prev-lamda_y, dim = 1)+torch.linalg.norm(lamda_z_prev-lamda_z, dim = 1)
									
			res_primal.append(primal_residual)
			res_fixed_point.append(fixed_point_residual)

		#alpha_agent, beta_agent, d_agent, lamda_x, lamda_y, lamda_z, primal_residual, s_bounds_x, s_bounds_y, s_bounds_z = self.compute_alpha_d(primal_sol_x, primal_sol_y, primal_sol_z, lamda_x, lamda_y, lamda_z, x_min, x_max, y_min, y_max, z_min, z_max)
	 
		#primal_sol_x, primal_sol_y, primal_sol_z  = self.compute_x(d_agent, alpha_agent, beta_agent, lamda_x, lamda_y, lamda_z, b_eq_x, b_eq_y, b_eq_z, x_max, x_min, y_max, y_min, z_min, z_max, s_bounds_x, s_bounds_y, s_bounds_z)

   
		res_primal_stack = torch.stack(res_primal )
		res_fixed_point_stack = torch.stack(res_fixed_point )

		accumulated_res_primal = torch.sum(res_primal_stack, dim = 0)/self.maxiter_1
		accumulated_res_fixed_point = torch.sum(res_fixed_point_stack, dim = 0)/self.maxiter_1	
  
		return primal_sol_x, primal_sol_y, res_primal, res_fixed_point, lamda_x, lamda_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack 
	

	def decoder_function(self, inp_norm, state_x, state_y, x_min, x_max, y_min, y_max, c_x_pred, c_y_pred):

		c_x_pred = c_x_pred.reshape(self.num_batch, self.nvar*self.num_agent)
		c_y_pred = c_y_pred.reshape(self.num_batch, self.nvar*self.num_agent)

		inp_feature = self.point_net(inp_norm)

		c_pred = torch.hstack(( c_x_pred, c_y_pred))
		inp_cat = torch.cat([inp_feature, c_pred], dim = 1)
	
		neural_output_batch = self.mlp(inp_cat)
	
		lamda_init = neural_output_batch[:, 0 : 2*self.nvar*self.num_agent ]
  
		c_guess = neural_output_batch[:, 2*self.nvar*self.num_agent: 4*self.nvar*self.num_agent ]
  
		lamda_x_init = lamda_init[:, 0 : self.nvar*self.num_agent] 
		lamda_y_init = lamda_init[:, self.nvar*self.num_agent : 2*self.nvar*self.num_agent]  
  
  
		c_x_guess = c_guess[:, 0: self.nvar*self.num_agent] + c_x_pred
		c_y_guess = c_guess[:, self.nvar*self.num_agent : 2*self.nvar*self.num_agent] + c_y_pred

		# c_x_guess = c_x_pred
		# c_y_guess = c_y_pred
		# c_z_guess = c_z_pred
  

  
		b_eq_x_init, b_eq_y_init = self.compute_boundary_vec_batch(state_x, state_y)

		primal_sol_x_init, primal_sol_y_init = self.qp_layer_init(b_eq_x_init, b_eq_y_init, c_x_guess, c_y_guess)

		res_primal = []
		res_fixed_point = []



		primal_sol_x, primal_sol_y, res_primal, res_fixed_point, lamda_x, lamda_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack = self.custom_forward_1(primal_sol_x_init, primal_sol_y_init, lamda_x_init, lamda_y_init, state_x, state_y, x_min, x_max, y_min, y_max, res_primal, res_fixed_point, c_x_pred, c_y_pred)



		return primal_sol_x, primal_sol_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack
	

	def decoder_function_without(self, inp_norm, state_x, state_y, x_min, x_max, y_min, y_max, c_x_pred, c_y_pred):

		c_x_pred = c_x_pred.reshape(self.num_batch, self.nvar*self.num_agent)
		c_y_pred = c_y_pred.reshape(self.num_batch, self.nvar*self.num_agent)
  
		lamda_x_init = torch.zeros_like(c_x_pred)
		lamda_y_init = torch.zeros_like(c_y_pred)
  
  
		c_x_guess = c_x_pred
		c_y_guess = c_y_pred

		# c_x_guess = c_x_pred
		# c_y_guess = c_y_pred
		# c_z_guess = c_z_pred
  

  
		b_eq_x_init, b_eq_y_init = self.compute_boundary_vec_batch(state_x, state_y)

		primal_sol_x_init, primal_sol_y_init = self.qp_layer_init(b_eq_x_init, b_eq_y_init, c_x_guess, c_y_guess)

		res_primal = []
		res_fixed_point = []



		primal_sol_x, primal_sol_y, res_primal, res_fixed_point, lamda_x, lamda_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack = self.custom_forward_1(primal_sol_x_init, primal_sol_y_init, lamda_x_init, lamda_y_init, state_x, state_y, x_min, x_max, y_min, y_max, res_primal, res_fixed_point, c_x_pred, c_y_pred)



		return primal_sol_x, primal_sol_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack
	


	def mlp_loss(self, accumulated_res_primal, accumulated_res_fixed_point, primal_sol_x, primal_sol_y, c_x_pred, c_y_pred):
	 
	
		primal_loss = (0.5 * (torch.mean(accumulated_res_primal)))
		# fixed_point_loss = 0.5 * (torch.mean(accumulated_res_fixed_point_norm))+0.5 * (torch.mean(accumulated_res_fixed_point))

		# primal_loss = 0.5 * (torch.mean(accumulated_res_primal))
		fixed_point_loss = (0.5 * (torch.mean(accumulated_res_fixed_point)))

		predict_acc_x = torch.linalg.norm( (self.A_acc_mat @ primal_sol_x.T).T, dim = 1)
		predict_acc_y = torch.linalg.norm( (self.A_acc_mat @ primal_sol_y.T).T, dim = 1)

		proj_x_loss = 0.5*self.rcl_loss(primal_sol_x, c_x_pred.reshape(self.num_batch, self.nvar*self.num_agent))
		proj_y_loss = 0.5*self.rcl_loss(primal_sol_y, c_y_pred.reshape(self.num_batch, self.nvar*self.num_agent))
  
		proj_loss = proj_x_loss+proj_y_loss

		# acc_loss_x = 0.5 * (torch.mean(predict_acc_x))

		# acc_loss_y = 0.5 * (torch.mean(predict_acc_y))

		# acc_loss_z = 0.5 * (torch.mean(predict_acc_z))

		loss = fixed_point_loss + (2*proj_loss) + primal_loss
		# loss = primal_loss
 
		return loss, fixed_point_loss, primal_loss 


	def forward(self, inp, state_x, state_y, x_min, x_max, y_min, y_max, c_x_pred, c_y_pred):
	 
		
		inp_norm = (inp - self.inp_mean) / self.inp_std
  
		primal_sol_x, primal_sol_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack = self.decoder_function(inp_norm, state_x, state_y, x_min, x_max, y_min, y_max, c_x_pred, c_y_pred)
		
		return primal_sol_x, primal_sol_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack





class learned_multi_agent_optim_single:
	
	def __init__(self, P, Pdot, Pddot, num_agent):
		
		self.num_agent = num_agent
		self.num_con = int(scipy.special.binom(self.num_agent,2))

		self.P = P
		self.Pdot = Pdot
		self.Pddot = Pddot

		# No. of Variables per agent
		self.nvar = P.shape[1]
		self.num = P.shape[0]

		self.a_agent = 0.4
		self.b_agent = 0.80
  
		self.v_max = 3.0
		self.v_min = 0.01

		self.a_max = 5.0
		
		# Parameters
		self.rho_agent = 1.0
		self.rho_ineq = 1.0
		self.rho_bounds = 1.0
		self.rho_ell = 1.0
		self.rho_projection = 1.00
		t_fin = 5
		self.weight_smoothness = 2.5

		self.maxiter_1 = 225
		self.maxiter_2 = 1
		self.tot_time = jnp.linspace(0, t_fin, self.num)

		self.A_projection  = jnp.eye(self.nvar*self.num_agent)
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

	def get_A_acc_mat(self):
		A_acc_mat = jnp.kron(jnp.eye(self.num_agent), self.Pddot) ################### smoothness cost of all agents stacked up
		return A_acc_mat
  
	def get_A_bounds(self):
		A_bounds_single_agent = jnp.vstack(( self.P, -self.P    ))
		return jnp.kron(jnp.eye(self.num_agent), A_bounds_single_agent), A_bounds_single_agent
  
	def get_A_fc(self):
		def get_A_r(i):
			tmp = jnp.hstack((jnp.zeros((i, self.num_agent-i)), - jnp.eye(i)) )
			tmp = tmp.at[:,self.num_agent-i-1].set(1)
			return tmp
		
		tmp = jnp.vstack([get_A_r(i) for i in jnp.arange(self.num_agent-1, 0, -1)])

		return jnp.kron(tmp, self.P)

	def get_A_eq(self):
		return jnp.kron(jnp.eye(self.num_agent), jnp.vstack([self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1] ]))
 
	def get_A_eq_init(self):
		return jnp.kron(jnp.eye(self.num_agent), jnp.vstack([self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1] ] ))

	def get_Q_x(self):
		Q = jnp.kron(jnp.eye(self.num_agent), self.weight_smoothness*jnp.dot(self.Pddot.T, self.Pddot)) 
		return Q

	def get_Q_y(self):
		Q = jnp.kron(jnp.eye(self.num_agent), self.weight_smoothness*jnp.dot(self.Pddot.T, self.Pddot))
		return Q

	def get_Q_tilde_inv(self, Q_x, Q_y, A_fc, A_eq_x, A_eq_y):
	 
		Q_tilda_inv_x = jnp.linalg.inv(jnp.vstack((jnp.hstack((self.rho_projection*self.A_projection + self.rho_agent*jnp.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds), A_eq_x.T)  ), 
									 jnp.hstack((A_eq_x, jnp.zeros(( A_eq_x.shape[0], A_eq_x.shape[0])))))))	
  
		Q_tilda_inv_y = jnp.linalg.inv(jnp.vstack((jnp.hstack(( self.rho_projection*self.A_projection + self.rho_agent*jnp.dot(A_fc.T, A_fc)+self.rho_bounds*jnp.dot(self.A_bounds.T, self.A_bounds), A_eq_y.T)), 
									 jnp.hstack((A_eq_y, jnp.zeros(( A_eq_y.shape[0], A_eq_y.shape[0])))))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y

	def get_Q_tilde_inv_init(self, Q_x, Q_y, A_fc, A_eq_x, A_eq_y):
	 
		Q_tilda_inv_x = jnp.linalg.inv(jnp.vstack((jnp.hstack((self.A_projection, A_eq_x.T)), 
									 jnp.hstack((A_eq_x, jnp.zeros((A_eq_x.shape[0], A_eq_x.shape[0])))))))	
  
		Q_tilda_inv_y = jnp.linalg.inv(jnp.vstack((jnp.hstack(( self.A_projection , A_eq_y.T)), 
									 jnp.hstack((A_eq_y, jnp.zeros(( A_eq_y.shape[0], A_eq_y.shape[0])))))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y


	def qp_layer_init(self, b_eq_x_init, b_eq_y_init, c_x_guess, c_y_guess):

		lincost_x = - jnp.dot(self.A_projection.T, c_x_guess)
		lincost_y = - jnp.dot(self.A_projection.T, c_y_guess)
		
					
		sol_x = jnp.dot(self.Q_tilda_inv_init_x, jnp.hstack([-lincost_x, b_eq_x_init]))
		sol_y = jnp.dot(self.Q_tilda_inv_init_y, jnp.hstack([-lincost_y, b_eq_y_init]))
		
		primal_sol_x = sol_x[0:self.nvar*self.num_agent]
		primal_sol_y = sol_y[0:self.nvar*self.num_agent]

		return primal_sol_x, primal_sol_y


	def compute_boundary_vec_single(self, state_x, state_y):

		b_eq_x = state_x.reshape(6, self.num_agent).T
		b_eq_y = state_y.reshape(6, self.num_agent).T 

		b_eq_x = b_eq_x.reshape(self.num_agent*(6))
		b_eq_y = b_eq_y.reshape(self.num_agent*(6))

		return b_eq_x, b_eq_y
	

	def compute_x(self, d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, c_x_pred, c_y_pred):

		b_agent_x = self.a_agent*d_agent*jnp.cos(alpha_agent)
		b_agent_y = self.a_agent*d_agent*jnp.sin(alpha_agent)
		
		x_max_temp = jnp.hstack((x_max*jnp.ones((self.num)), -x_min*jnp.ones((self.num))))
		x_max_vec = jnp.tile(x_max_temp, (self.num_agent))

		y_max_temp = jnp.hstack((y_max*jnp.ones((self.num)), -y_min*jnp.ones((self.num))))
		y_max_vec = jnp.tile(y_max_temp, (self.num_agent))
		
		b_bounds_x = x_max_vec
		b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		b_bounds_y_aug = b_bounds_y-s_bounds_y
 	
		lincost_x = -lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_x)-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_x_aug)-self.rho_projection*jnp.dot(self.A_projection.T, c_x_pred)
		lincost_y = -lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, b_agent_y)-self.rho_bounds*jnp.dot(self.A_bounds.T, b_bounds_y_aug)-self.rho_projection*jnp.dot(self.A_projection.T, c_y_pred)
  	
		sol_x = jnp.dot(self.Q_tilda_inv_x, jnp.hstack((-lincost_x, b_eq_x )))
		sol_y = jnp.dot(self.Q_tilda_inv_y, jnp.hstack((-lincost_y, b_eq_y )))

		primal_sol_x = sol_x[0:self.num_agent*self.nvar]
		primal_sol_y = sol_y[0:self.num_agent*self.nvar]
		
		s_bounds_x = jnp.maximum(jnp.zeros((2*self.num*self.num_agent)), -jnp.dot(self.A_bounds, primal_sol_x)+b_bounds_x)
		s_bounds_y = jnp.maximum(jnp.zeros((2*self.num*self.num_agent)), -jnp.dot(self.A_bounds, primal_sol_y)+b_bounds_y)
		
		return primal_sol_x, primal_sol_y

 
	def compute_alpha_d(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_min, x_max, y_min, y_max):

		wc_alpha_agent = jnp.dot(self.A_fc, primal_sol_x) 
		ws_alpha_agent = jnp.dot(self.A_fc, primal_sol_y) 

		alpha_agent = jnp.arctan2(ws_alpha_agent, wc_alpha_agent )
		r_agent = jnp.sqrt((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+self.epsilon)

		d_agent_temp = r_agent
		d_agent = jnp.maximum(jnp.ones((self.num_con*(self.num))), d_agent_temp)

		res_x_agent = wc_alpha_agent - (self.a_agent) * d_agent * jnp.cos(alpha_agent)
		res_y_agent = ws_alpha_agent - (self.a_agent) * d_agent * jnp.sin(alpha_agent)
  
		x_max_temp = jnp.hstack(( x_max*jnp.ones((self.num)),  -x_min*jnp.ones((self.num))))
		x_max_vec = jnp.tile(x_max_temp, (self.num_agent))

		y_max_temp = jnp.hstack(( y_max*jnp.ones((self.num)),  -y_min*jnp.ones((self.num))))
		y_max_vec = jnp.tile(y_max_temp, (self.num_agent))

		b_bounds_x = x_max_vec
		b_bounds_y = y_max_vec
		
		s_bounds_x = jnp.maximum(jnp.zeros((2*self.num*self.num_agent)), -jnp.dot(self.A_bounds, primal_sol_x)+b_bounds_x)
		s_bounds_y = jnp.maximum(jnp.zeros((2*self.num*self.num_agent)), -jnp.dot(self.A_bounds, primal_sol_y)+b_bounds_y)
		
		res_bounds_x = jnp.dot(self.A_bounds, primal_sol_x)-b_bounds_x+s_bounds_x
		res_bounds_y = jnp.dot(self.A_bounds, primal_sol_y)-b_bounds_y+s_bounds_y	

		lamda_x = lamda_x-self.rho_agent*jnp.dot(self.A_fc.T, res_x_agent)-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_x)
		lamda_y = lamda_y-self.rho_agent*jnp.dot(self.A_fc.T, res_y_agent)-self.rho_bounds*jnp.dot(self.A_bounds.T, res_bounds_y)

		primal_residual = jnp.linalg.norm(res_x_agent, axis = 0)+jnp.linalg.norm(res_y_agent, axis = 0)\
  						 +jnp.linalg.norm(res_bounds_x, axis = 0)+jnp.linalg.norm(res_bounds_y, axis = 0)
		
		return alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, s_bounds_x, s_bounds_y
	

	def custom_forward(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, state_x, state_y, x_min, x_max, y_min, y_max, c_x_pred, c_y_pred):

		b_eq_x, b_eq_y = self.compute_boundary_vec_single(state_x, state_y)

		def scan_fun(carry, idx):

			primal_sol_x_prev, primal_sol_y_prev, lamda_x_prev, lamda_y_prev = carry
			alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, s_bounds_x, s_bounds_y = self.compute_alpha_d(primal_sol_x_prev, primal_sol_y_prev, lamda_x_prev, lamda_y_prev, x_min, x_max, y_min, y_max)
			primal_sol_x, primal_sol_y = self.compute_x(d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, c_x_pred, c_y_pred)
   
			primal_sol = jnp.hstack(( primal_sol_x, primal_sol_y))
			primal_sol_prev = jnp.hstack(( primal_sol_x_prev, primal_sol_y_prev))
   
			lamda_prev = jnp.hstack(( lamda_x_prev, lamda_y_prev))
			lamda = jnp.hstack(( lamda_x, lamda_y))
		
			fixed_point_residual = jnp.linalg.norm(primal_sol_prev-primal_sol, axis=0) + jnp.linalg.norm(lamda_prev-lamda, axis=0)

			return (primal_sol_x, primal_sol_y, lamda_x, lamda_y), (primal_residual, fixed_point_residual)

		(primal_sol_x, primal_sol_y, lamda_x, lamda_y), (res_primal_stack, res_fixed_point_stack) = jax.lax.scan(scan_fun, (primal_sol_x, primal_sol_y, lamda_x, lamda_y), jnp.arange(self.maxiter_1))
		accumulated_res_primal = jnp.sum(res_primal_stack, axis = 0)/self.maxiter_1
		accumulated_res_fixed_point = jnp.sum(res_fixed_point_stack, axis = 0)/self.maxiter_1	
  
		return primal_sol_x, primal_sol_y, lamda_x, lamda_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack 
	


