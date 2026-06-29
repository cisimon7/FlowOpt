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


class FlowStatsObs2D(th.nn.Module):
	def __init__(self, nf=8):
		super().__init__()

		NUM_AGENT, NUM_OBS = 16, 3
		NVAR, NDIM = 11, 2

		nd = nf * 2
		self.start_goal_model = th.nn.Sequential(
			th.nn.ConvTranspose2d(in_channels=(NUM_AGENT+NUM_OBS), out_channels=nd, kernel_size=(5, 1)),
			th.nn.BatchNorm2d(nd),
			th.nn.LeakyReLU(),

			th.nn.ConvTranspose2d(in_channels=nd, out_channels=nd, kernel_size=(5, 1)),
			th.nn.BatchNorm2d(nd),
			th.nn.LeakyReLU(),

			th.nn.ConvTranspose2d(in_channels=nd, out_channels=nd, kernel_size=(5, 1)),
			th.nn.BatchNorm2d(nd),
			th.nn.LeakyReLU(),

			th.nn.ConvTranspose2d(in_channels=nd, out_channels=nd, kernel_size=(5, 1)),
			th.nn.BatchNorm2d(nd),
			th.nn.LeakyReLU(),
			
			th.nn.Conv2d(in_channels=nd, out_channels=NUM_AGENT, kernel_size=(14, 3), padding=(3, 1), bias=False)
		)

		self.gen_model = th.nn.ModuleList([
			th.nn.Sequential(
				th.nn.Conv2d(in_channels=(2*NUM_AGENT)+1, out_channels=nf, kernel_size=(11, 2), padding=(11//2, 2), bias=False),
				th.nn.BatchNorm2d(nf),
				th.nn.Tanh(),
				th.nn.AdaptiveAvgPool2d((NVAR, NDIM))
			)
		])

		self.gen_model.extend([
			th.nn.Sequential(
				th.nn.Conv2d(in_channels=nf+1, out_channels=nf, kernel_size=(11, 2), padding=(11//2, 2), bias=False),
				th.nn.BatchNorm2d(nf),
				th.nn.Tanh(),
				th.nn.AdaptiveAvgPool2d((NVAR, NDIM))
			)
			for _ in range(5)
		])

		self.gen_model.append(
			th.nn.Sequential(
				th.nn.Conv2d(in_channels=nf, out_channels=NUM_AGENT, kernel_size=(1, 1))
			)
		)

	def condition(self, cond1, cond2):
		cond = th.concat([cond1, cond2], axis=1)
		return self.start_goal_model(cond)
	
	def forward(self, x_t, cond, t):
		x_t = th.concat([x_t, cond], axis=1)
		for i, layer in enumerate(self.gen_model):
			if i < len(self.gen_model) - 1:
				x_t = th.concat([x_t, t * th.ones_like(x_t[:, :1])], dim=1)
				
			x_t = layer(x_t)
		
		return x_t
	
	def step(self, x_t, cond, t_start, t_end):
		t_start = t_start.reshape(1, 1, 1, 1).expand(x_t.shape[0], 1, 1, 1)
		return x_t + (t_end - t_start) * self(
			x_t + self(x_t, cond, t_start) * (t_end - t_start) / 2,
			cond,
			t_start + (t_end - t_start) / 2
		)
	
	def step_qp(self, x_t, cond, t_start, t_end):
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

	def __init__(self, P, Pdot, Pddot, point_net, num_batch, num_agent, min_inp, max_inp, inp_mean, inp_std, mlp, mlp_obs, num_obs, ra_obs, rb_obs):
		super(learned_multi_agent_optim, self).__init__()

		self.device = device

		self.point_net = point_net 
		self.mlp = mlp
		self.mlp_obs = mlp_obs

		self.min_inp = min_inp 
		self.max_inp = max_inp 

		self.inp_mean = inp_mean
		self.inp_std = inp_std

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

		self.P = P.to(device)
		self.Pdot = Pdot.to(device)
		self.Pddot = Pddot.to(device)

		# No. of Variables per agent
		self.nvar = P.size(dim = 1)
		self.num = P.size(dim = 0)
		self.num_batch = num_batch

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
		self.maxiter = 25
		self.tot_time = torch.linspace(0, self.t_fin, self.num, device=device)

		######## computing all the necessary matrices
  
		self.A_projection  = torch.eye(self.nvar*self.num_agent, device = self.device)

		A_bounds, A_bounds_single_agent = self.get_A_bounds()
  
		self.A_bounds = A_bounds
		self.A_bounds_single_agent = A_bounds_single_agent
  		
		self.Q_x = self.get_Q_x()
  
		self.Q_y = self.get_Q_y()
  
		self.A_fc = self.get_A_fc()

		A_obs = self.get_A_obs()
		self.A_obs = A_obs

		A_v = self.get_A_v()

		A_p = self.get_A_p()
		self.A_p = A_p
  
		A_a = self.get_A_a()
		
		self.A_eq_x = self.get_A_eq_x()
  
		self.A_eq_y = self.get_A_eq_y()
  
		self.Q_tilda_inv_x, self.Q_tilda_inv_y = self.get_Q_tilde_inv(self.Q_x, self.Q_y, self.A_fc, self.A_eq_x, self.A_eq_y)
		self.Q_tilda_inv_init_x, self.Q_tilda_inv_init_y = self.get_Q_tilde_inv_init(self.Q_x, self.Q_y, self.A_fc, self.A_eq_x, self.A_eq_y)

		self.compute_boundary_vec_batch = (torch.vmap(self.compute_boundary_vec_single, in_dims = (0, 0)  ))
		self.compute_obs_trajectories_batch = torch.vmap(self.compute_obs_trajectories, in_dims = (0, 0, 0, 0)  )

		self.epsilon = 0.000001
		self.rcl_loss = nn.MSELoss()

	def get_A_bounds(self):
		A_bounds_single_agent = torch.vstack(( self.P, -self.P    ))
		return torch.kron(torch.eye(self.num_agent, device=self.device), A_bounds_single_agent ), A_bounds_single_agent

	def get_A_v(self):
		return torch.kron(torch.eye(self.num_agent, device=self.device), self.Pdot )
	
	def get_A_p(self):
		return torch.kron(torch.eye(self.num_agent, device=self.device), self.P )

	def get_A_a(self):
		return torch.kron(torch.eye(self.num_agent, device=self.device), self.Pddot )
	
	def get_A_obs(self):
		return torch.kron(torch.eye(self.num_agent, device=self.device), torch.tile(self.P, (self.num_obs, 1)  )   )

	def get_Q_x(self):
		Q = torch.kron(torch.eye(self.num_agent, device=self.device), self.weight_smoothness*torch.mm(self.Pddot.T, self.Pddot)) ################### smoothness cost and desired velocity cost of all agents stacked up
		return Q

	def get_Q_y(self):
		Q = torch.kron(torch.eye(self.num_agent, device=self.device), self.weight_smoothness*torch.mm(self.Pddot.T, self.Pddot)) ################### smoothness cost and lane merging cost of all agents stacked up
		return Q

	def get_A_fc(self):
		def get_A_r(i):
			tmp = torch.hstack((torch.zeros((i, self.num_agent-i), device=self.device), -torch.eye(i, device=self.device)))
			tmp[:,self.num_agent-i-1]=1
			return tmp
		
		tmp = torch.vstack([get_A_r(i) for i in torch.arange(self.num_agent-1, 0, -1)])
		return torch.kron(tmp, self.P)

	def get_A_eq_x(self):
		return torch.kron(torch.eye(self.num_agent, device=self.device), torch.vstack((self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1]  )))

	def get_A_eq_y(self):
		return torch.kron(torch.eye(self.num_agent, device=self.device), torch.vstack((self.P[0], self.Pdot[0], self.Pddot[0], self.P[-1], self.Pdot[-1], self.Pddot[-1]  )))

	def get_Q_tilde_inv(self, Q_x, Q_y, A_fc, A_eq_x, A_eq_y):
	 
		Q_tilda_inv_x = torch.linalg.inv(torch.vstack((torch.hstack(( self.rho_projection*torch.mm(self.A_projection.T, self.A_projection) + self.rho_agent*torch.mm(A_fc.T, A_fc)+self.rho_bounds*torch.mm(self.A_bounds.T, self.A_bounds)+self.rho_obs*torch.mm(self.A_obs.T, self.A_obs), A_eq_x.T)), 
									 torch.hstack((A_eq_x, torch.zeros((A_eq_x.size()[0], A_eq_x.size()[0]), device=self.device))))))	
  
		Q_tilda_inv_y = torch.linalg.inv(torch.vstack((torch.hstack(( self.rho_projection*torch.mm(self.A_projection.T, self.A_projection) + self.rho_agent*torch.mm(A_fc.T, A_fc)+self.rho_bounds*torch.mm(self.A_bounds.T, self.A_bounds)+self.rho_obs*torch.mm(self.A_obs.T, self.A_obs), A_eq_y.T)), 
									 torch.hstack((A_eq_y, torch.zeros((A_eq_y.size()[0], A_eq_y.size()[0]), device=self.device))))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y
	
	def get_Q_tilde_inv_init(self, Q_x, Q_y, A_fc, A_eq_x, A_eq_y):
	 
		Q_tilda_inv_x = torch.linalg.inv(torch.vstack((torch.hstack(( self.A_projection , A_eq_x.T)  ), 
									 torch.hstack((A_eq_x, torch.zeros(( A_eq_x.size(dim = 0), A_eq_x.size(dim = 0)  ), device = self.device)  )))))	
  
		Q_tilda_inv_y = torch.linalg.inv(torch.vstack((torch.hstack(( self.A_projection , A_eq_y.T)), 
									 torch.hstack((A_eq_y, torch.zeros(( A_eq_y.size(dim = 0), A_eq_y.size(dim = 0)   ), device = self.device)   )))))	
  
		return Q_tilda_inv_x, Q_tilda_inv_y

	def compute_obs_trajectories(self, x_obs, y_obs, vx_obs, vy_obs):

		x_obs_traj = (x_obs + vx_obs * self.tot_time[:, None]).T # num_obs x num
		y_obs_traj = (y_obs + vy_obs * self.tot_time[:, None]).T
		
		x_obs_traj = x_obs_traj.reshape(self.num_obs*self.num)
		y_obs_traj = y_obs_traj.reshape(self.num_obs*self.num)

		x_obs_traj_joint = torch.tile(x_obs_traj, (self.num_agent,))
		y_obs_traj_joint = torch.tile(y_obs_traj, (self.num_agent,))

		return x_obs_traj_joint, y_obs_traj_joint

	def compute_boundary_vec_single(self, state_x, state_y):
	
		b_eq_x = state_x.reshape(6, self.num_agent).T 
		b_eq_y = state_y.reshape(6, self.num_agent).T 

		b_eq_x = b_eq_x.reshape(self.num_agent*6)
		b_eq_y = b_eq_y.reshape(self.num_agent*6)

		return b_eq_x, b_eq_y

	def qp_layer_init(self, b_eq_x_init, b_eq_y_init, c_x_guess, c_y_guess):

		lincost_x = torch.zeros((self.num_batch, self.nvar*self.num_agent  ), device = device)-torch.mm(self.A_projection.T, c_x_guess.T).T
		lincost_y = torch.zeros((self.num_batch, self.nvar*self.num_agent  ), device = device)-torch.mm(self.A_projection.T, c_y_guess.T).T
		
		sol_x = torch.mm(self.Q_tilda_inv_init_x, torch.hstack([-lincost_x, b_eq_x_init]).T).T
		sol_y = torch.mm(self.Q_tilda_inv_init_y, torch.hstack([-lincost_y, b_eq_y_init]).T).T
		
		primal_sol_x = sol_x[:, 0:self.nvar*self.num_agent]
		primal_sol_y = sol_y[:, 0:self.nvar*self.num_agent]

		return primal_sol_x, primal_sol_y

	def compute_x(self, d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs, c_x_pred, c_y_pred):

		b_agent_x = self.a_agent*d_agent*torch.cos(alpha_agent)
		b_agent_y = self.a_agent*d_agent*torch.sin(alpha_agent)

		b_obs_x = x_obs_traj_joint+self.a_obs*d_obs*torch.cos(alpha_obs)
		b_obs_y = y_obs_traj_joint+self.a_obs*d_obs*torch.sin(alpha_obs)
		
		x_max_temp = torch.hstack(( x_max*torch.ones((self.num_batch, self.num  ), device=self.device),  -x_min*torch.ones((self.num_batch, self.num  ), device=self.device)       ))
		x_max_vec = torch.tile(x_max_temp, (1, self.num_agent)  )

		y_max_temp = torch.hstack(( y_max*torch.ones((self.num_batch, self.num  ), device=self.device),  -y_min*torch.ones((self.num_batch, self.num  ), device=self.device)       ))
		y_max_vec = torch.tile(y_max_temp, (1, self.num_agent)  )

		b_bounds_x = x_max_vec
		b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		b_bounds_y_aug = b_bounds_y-s_bounds_y
  
		lincost_x = -lamda_x-self.rho_agent*torch.mm(self.A_fc.T, b_agent_x.T).T-self.rho_bounds*torch.mm(self.A_bounds.T, b_bounds_x_aug.T).T-self.rho_obs*torch.mm(self.A_obs.T, b_obs_x.T).T-self.rho_projection*torch.mm(self.A_projection.T, c_x_pred.T).T
		lincost_y = -lamda_y-self.rho_agent*torch.mm(self.A_fc.T, b_agent_y.T).T-self.rho_bounds*torch.mm(self.A_bounds.T, b_bounds_y_aug.T).T-self.rho_obs*torch.mm(self.A_obs.T, b_obs_y.T).T-self.rho_projection*torch.mm(self.A_projection.T, c_y_pred.T).T
  	
		sol_x = torch.mm(self.Q_tilda_inv_x, torch.hstack(( -lincost_x, b_eq_x )).T).T
		sol_y = torch.mm(self.Q_tilda_inv_y, torch.hstack(( -lincost_y, b_eq_y )).T).T
  
		################## from here
		primal_sol_x = sol_x[:, 0:self.num_agent*self.nvar]
		primal_sol_y = sol_y[:, 0:self.num_agent*self.nvar]
  
		# s_bounds_x = torch.maximum( torch.zeros(( self.num_batch, 2*self.num*self.num_agent ), device=self.device), - torch.mm(self.A_bounds, primal_sol_x.T).T+b_bounds_x  )
		# s_bounds_y = torch.maximum( torch.zeros(( self.num_batch, 2*self.num*self.num_agent ), device=self.device), - torch.mm(self.A_bounds, primal_sol_y.T).T+b_bounds_y  )

		# res_bounds_x = torch.mm(self.A_bounds, primal_sol_x.T).T-b_bounds_x+s_bounds_x
		# res_bounds_y = torch.mm(self.A_bounds, primal_sol_y.T).T-b_bounds_y+s_bounds_y	
 
		return primal_sol_x, primal_sol_y

	def compute_alpha_d(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_obs_traj_joint, y_obs_traj_joint, x_min, x_max, y_min, y_max):
	 
		##############computing xi-xj

		wc_alpha_agent = torch.mm(self.A_fc, primal_sol_x.T).T ### xi-xj
  
		ws_alpha_agent = torch.mm(self.A_fc, primal_sol_y.T).T ### yi-yj
		alpha_agent = torch.arctan2(ws_alpha_agent, wc_alpha_agent )
  
		r_agent = torch.sqrt((wc_alpha_agent**2/self.a_agent**2)+(ws_alpha_agent**2/self.a_agent**2)+self.epsilon )

		d_agent_temp = r_agent
  
		d_agent = torch.maximum(torch.ones((self.num_batch, self.num_con*(self.num) ), device=self.device), d_agent_temp )
  

		###################################### for obstacles

		x_extend = torch.mm(self.A_obs, primal_sol_x.T).T 
		y_extend = torch.mm(self.A_obs, primal_sol_y.T).T

		wc_alpha_obs = (x_extend - x_obs_traj_joint)
		ws_alpha_obs = (y_extend - y_obs_traj_joint)

		wc_alpha = wc_alpha_obs.reshape(self.num_batch, self.num * self.num_obs*self.num_agent)
		ws_alpha = ws_alpha_obs.reshape(self.num_batch, self.num * self.num_obs*self.num_agent)

		alpha_obs = torch.arctan2(ws_alpha_obs, wc_alpha_obs )
		r_obs = torch.sqrt((wc_alpha_obs**2/self.a_obs**2)+(ws_alpha_obs**2/self.a_obs**2)+self.epsilon )
  
		d_temp = r_obs
		d_obs = torch.maximum(torch.ones((self.num_batch, self.num * self.num_obs*self.num_agent), device=self.device), d_temp)
  
		res_x_obs_vec = wc_alpha - self.a_obs * d_obs * torch.cos(alpha_obs)
		res_y_obs_vec = ws_alpha - self.a_obs * d_obs * torch.sin(alpha_obs)
	
		res_x_agent = wc_alpha_agent-(self.a_agent)*d_agent*torch.cos(alpha_agent)
		res_y_agent = ws_alpha_agent-(self.a_agent)*d_agent*torch.sin(alpha_agent)


		x_max_temp = torch.hstack(( x_max*torch.ones((self.num_batch, self.num  ), device=self.device),  -x_min*torch.ones((self.num_batch, self.num  ), device=self.device)       ))
		x_max_vec = torch.tile(x_max_temp, (1, self.num_agent)  )

		y_max_temp = torch.hstack(( y_max*torch.ones((self.num_batch, self.num  ), device=self.device),  -y_min*torch.ones((self.num_batch, self.num  ), device=self.device)       ))
		y_max_vec = torch.tile(y_max_temp, (1, self.num_agent)  )

		b_bounds_x = x_max_vec
		# b_bounds_x_aug = b_bounds_x-s_bounds_x

		b_bounds_y = y_max_vec
		# b_bounds_y_aug = b_bounds_y-s_bounds_y

		s_bounds_x = torch.maximum( torch.zeros(( self.num_batch, 2*self.num*self.num_agent ), device=self.device), - torch.mm(self.A_bounds, primal_sol_x.T).T+b_bounds_x  )
		s_bounds_y = torch.maximum( torch.zeros(( self.num_batch, 2*self.num*self.num_agent ), device=self.device), - torch.mm(self.A_bounds, primal_sol_y.T).T+b_bounds_y  )

		res_bounds_x = torch.mm(self.A_bounds, primal_sol_x.T).T-b_bounds_x+s_bounds_x
		res_bounds_y = torch.mm(self.A_bounds, primal_sol_y.T).T-b_bounds_y+s_bounds_y	
	
		lamda_x = lamda_x-self.rho_agent*torch.mm(self.A_fc.T, res_x_agent.T).T-self.rho_bounds*torch.mm(self.A_bounds.T, res_bounds_x.T).T-self.rho_obs*torch.mm(self.A_obs.T, res_x_obs_vec.T).T
		lamda_y = lamda_y-self.rho_agent*torch.mm(self.A_fc.T, res_y_agent.T).T-self.rho_bounds*torch.mm(self.A_bounds.T, res_bounds_y.T).T-self.rho_obs*torch.mm(self.A_obs.T, res_y_obs_vec.T).T
			
		primal_residual = torch.linalg.norm(res_x_agent, axis = 1)+torch.linalg.norm(res_y_agent, axis = 1)\
  						 +torch.linalg.norm(res_bounds_x, axis = 1)+torch.linalg.norm(res_bounds_y, axis = 1)\
						 +torch.linalg.norm(res_x_obs_vec, axis = 1)+torch.linalg.norm(res_y_obs_vec, axis = 1)

		return alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs, s_bounds_x, s_bounds_y
	
	def custom_forward(self, primal_sol_x, primal_sol_y, lamda_x, lamda_y, state_x, state_y, x_min, x_max, y_min, y_max, x_obs, y_obs, vx_obs, vy_obs, c_x_pred, c_y_pred):
	
		b_eq_x, b_eq_y = self.compute_boundary_vec_batch(state_x, state_y)
		x_obs_traj_joint, y_obs_traj_joint = self.compute_obs_trajectories_batch(x_obs, y_obs, vx_obs, vy_obs)

		res_primal = []
		res_fixed_point = []

		for i in range(0, self.maxiter):
	  
			primal_sol_x_prev = primal_sol_x.clone()
			primal_sol_y_prev = primal_sol_y.clone()
			
			lamda_x_prev = lamda_x.clone()
			lamda_y_prev = lamda_y.clone()
	  
			alpha_agent, d_agent, lamda_x, lamda_y, primal_residual, alpha_obs, d_obs, s_bounds_x, s_bounds_y = self.compute_alpha_d(primal_sol_x, primal_sol_y, lamda_x, lamda_y, x_obs_traj_joint, y_obs_traj_joint, x_min, x_max, y_min, y_max)
			primal_sol_x, primal_sol_y = self.compute_x(d_agent, alpha_agent, lamda_x, lamda_y, b_eq_x, b_eq_y, x_max, x_min, y_max, y_min, s_bounds_x, s_bounds_y, x_obs_traj_joint, y_obs_traj_joint, alpha_obs, d_obs, c_x_pred, c_y_pred)
	 
			fixed_point_residual = torch.linalg.norm( primal_sol_x_prev-primal_sol_x, axis = 1  )+torch.linalg.norm( primal_sol_y_prev-primal_sol_y, axis = 1  )\
						   + torch.linalg.norm(lamda_x_prev-lamda_x, axis = 1)+torch.linalg.norm(lamda_y_prev-lamda_y, axis = 1)
			
			res_primal.append(primal_residual)
			res_fixed_point.append(fixed_point_residual)
		
		res_primal_stack = torch.stack(res_primal )
		res_fixed_point_stack = torch.stack(res_fixed_point )

		accumulated_res_primal = torch.sum(res_primal_stack, dim = 0)/self.maxiter
		accumulated_res_fixed_point = torch.sum(res_fixed_point_stack, dim = 0)/self.maxiter	
  
		return primal_sol_x, primal_sol_y, res_primal, res_fixed_point, lamda_x, lamda_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack
	
	def decoder_function(self, inp_norm, state_x, state_y, x_min, x_max, y_min, y_max, x_obs, y_obs, vx_obs, vy_obs, c_x_pred, c_y_pred):

		c_x_pred = c_x_pred.reshape(self.num_batch, self.nvar*self.num_agent)
		c_y_pred = c_y_pred.reshape(self.num_batch, self.nvar*self.num_agent)

		inp_feature = self.point_net(inp_norm)
		# obs_features = self.mlp_obs(torch.cat([x_obs, y_obs, vx_obs, vy_obs], dim=-1))
		obs_features = self.mlp_obs(torch.cat([
			0.3 * th.ones_like(torch.stack([x_obs, y_obs], dim=1)), 
			torch.stack([x_obs, y_obs], dim=1), 
			torch.stack([vx_obs, vy_obs], dim=1)
		], dim=-1))

		c_pred = torch.hstack(( c_x_pred, c_y_pred))
		inp_cat = torch.cat([inp_feature, c_pred, obs_features], dim = 1)
	
		neural_output_batch = self.mlp(inp_cat)
	
		lamda_init = neural_output_batch[:, 0 : 2*self.nvar*self.num_agent ]
  
		c_guess = neural_output_batch[:, 2*self.nvar*self.num_agent: 4*self.nvar*self.num_agent ]
  
		lamda_x_init = lamda_init[:, 0 : self.nvar*self.num_agent] 
		lamda_y_init = lamda_init[:, self.nvar*self.num_agent : 2*self.nvar*self.num_agent]  
  
  
		c_x_guess = c_guess[:, 0: self.nvar*self.num_agent] + c_x_pred
		c_y_guess = c_guess[:, self.nvar*self.num_agent : 2*self.nvar*self.num_agent] + c_y_pred

		b_eq_x_init, b_eq_y_init = self.compute_boundary_vec_batch(state_x, state_y)
		primal_sol_x_init, primal_sol_y_init = self.qp_layer_init(b_eq_x_init, b_eq_y_init, c_x_guess, c_y_guess)

		primal_sol_x, primal_sol_y, res_primal, res_fixed_point, lamda_x, lamda_y, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack = self.custom_forward(primal_sol_x_init, primal_sol_y_init, lamda_x_init, lamda_y_init, state_x, state_y, x_min, x_max, y_min, y_max, x_obs, y_obs, vx_obs, vy_obs, c_x_pred, c_y_pred)

		return primal_sol_x, primal_sol_y, c_x_guess, c_y_guess, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack

	def forward(self, inp, state_x, state_y, x_min, x_max, y_min, y_max, x_obs, y_obs, vx_obs, vy_obs, c_x_pred, c_y_pred):
	 
		
		inp_norm = (inp - self.inp_mean) / self.inp_std
  
		primal_sol_x, primal_sol_y, c_x_guess, c_y_guess, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack = self.decoder_function(inp_norm, state_x, state_y, x_min, x_max, y_min, y_max, x_obs, y_obs, vx_obs, vy_obs, c_x_pred, c_y_pred)
		
		return primal_sol_x, primal_sol_y, c_x_guess, c_y_guess, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack

	def mlp_loss(self, accumulated_res_primal, accumulated_res_fixed_point, primal_sol_x, primal_sol_y, c_x_pred, c_y_pred):
	 
	
		primal_loss = (0.5 * (torch.mean(accumulated_res_primal)))
		fixed_point_loss = (0.5 * (torch.mean(accumulated_res_fixed_point)))

		proj_x_loss = 0.5*self.rcl_loss(primal_sol_x, c_x_pred.reshape(self.num_batch, self.nvar*self.num_agent))
		proj_y_loss = 0.5*self.rcl_loss(primal_sol_y, c_y_pred.reshape(self.num_batch, self.nvar*self.num_agent))
  
		proj_loss = proj_x_loss+proj_y_loss
		loss = fixed_point_loss+proj_loss+primal_loss
 
		return loss, fixed_point_loss, primal_loss 
	
