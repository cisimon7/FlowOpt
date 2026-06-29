import torch as th
from .model_sf_multi_agent_3_2d import learned_multi_agent_optim, MLP, PointNet
from .model_sf_multi_agent_3_stat_obs_2d import learned_multi_agent_optim as learned_multi_agent_optim_obs, MLP as MLPObs, PointNet as PointNetObs
from .bernstein_torch import bernstein_coeff_order10_new



def extract_sf_models_obs(model_pth, t_fin=5.0, num=50, num_obs=8, num_agent=16, device="cuda", num_batch=100, min_inp=None, max_inp=None, inp_mean=None, inp_std=None):

    tot_time = th.linspace(0, t_fin, num)
    tot_time_copy = tot_time.reshape(num, 1)
    P, Pdot, Pddot = bernstein_coeff_order10_new(10, tot_time_copy[0], tot_time_copy[-1], tot_time_copy)
    # P_diag = torch.block_diag(P, P)
    # Pddot_diag = torch.block_diag(Pddot, Pddot)

    nvar = P.size(dim = 1)

    num_eq = 96

    num_via_xyz = 2 
    num_via_points = 2*num_via_xyz

    P = P.to(device) 
    Pdot = Pdot.to(device)
    # P_diag = P_diag.to(device)
    # Pddot_diag = Pddot_diag.to(device)

    num_agent = 16

    # pcd_features = 18*num_agent
    pcd_features = 4*nvar*num_agent

    inp_dim = pcd_features
    # inp_dim = 18*num_agent
    hidden_dim = 2*2048
    out_dim = 2*nvar*num_agent+2*nvar*num_agent


    inp_dim_mlp = (pcd_features+2*nvar*num_agent) + 12
    hidden_dim_mlp = hidden_dim
    out_dim_mlp = out_dim

    # inp_dim_mlp_2 = 6*nvar*num_agent+pcd_features
    # hidden_dim_mlp = hidden_dim
    # out_dim_mlp_2 = 9*nvar*num_agent


    #########################33

    mlp = MLPObs(inp_dim_mlp, hidden_dim_mlp, out_dim_mlp)

    # mlp_2 = MLP(inp_dim_mlp_2, hidden_dim_mlp, out_dim_mlp_2)

    point_net = PointNetObs(inp_channel=12, emb_dims=2048, output_channels=pcd_features)
    mlp_obs = PointNetObs(inp_channel=2, emb_dims=64, output_channels=12)

    ###############################################################

    model = learned_multi_agent_optim_obs(P, Pdot, Pddot, point_net, num_batch, num_agent, min_inp, max_inp, inp_mean, inp_std, mlp, mlp_obs, num_obs, 0.3, 0.3).to(device)
    model.load_state_dict(th.load(model_pth, weights_only=True))
    model.eval()

    return model, model.point_net, model.mlp, model.mlp_obs



def extract_sf_models(model_pth, t_fin=5.0, num=50, num_agent=16, device="cuda", num_batch=100, min_inp=None, max_inp=None, inp_mean=None, inp_std=None):

    tot_time = th.linspace(0, t_fin, num)
    tot_time_copy = tot_time.reshape(num, 1)
    P, Pdot, Pddot = bernstein_coeff_order10_new(10, tot_time_copy[0], tot_time_copy[-1], tot_time_copy)
    # P_diag = torch.block_diag(P, P)
    # Pddot_diag = torch.block_diag(Pddot, Pddot)

    nvar = P.size(dim = 1)

    num_eq = 96

    num_via_xyz = 2 
    num_via_points = 2*num_via_xyz

    P = P.to(device) 
    Pdot = Pdot.to(device)

    pcd_features = 4*nvar*num_agent

    inp_dim = pcd_features
    # inp_dim = 18*num_agent
    hidden_dim = 2048
    out_dim = 2*nvar*num_agent+2*nvar*num_agent

    inp_dim_mlp = (pcd_features+2*nvar*num_agent)
    hidden_dim_mlp = hidden_dim
    out_dim_mlp = out_dim

    # inp_dim_mlp_2 = 6*nvar*num_agent+pcd_features
    # hidden_dim_mlp = hidden_dim
    # out_dim_mlp_2 = 9*nvar*num_agent


    #########################33

    mlp = MLP(inp_dim_mlp, hidden_dim_mlp, out_dim_mlp)
    point_net = PointNet(inp_channel=12, emb_dims=2048, output_channels=pcd_features)

    ###############################################################

    model = learned_multi_agent_optim(P, Pdot, Pddot, point_net, num_batch, num_agent, min_inp, max_inp, inp_mean, inp_std, mlp).to(device)
    model.load_state_dict(th.load(model_pth, weights_only=True))
    model.eval()

    return model, model.point_net, model.mlp

