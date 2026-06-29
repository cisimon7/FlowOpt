import csv
import numpy as np
from torch.utils.data import Dataset


class MultiAgentSFDatasetObs(Dataset):
    def __init__(self, path="/home/ims_simon/neural_multi_robot/training_scripts/dataset/box_data_10k_16_agents_with_obs_2d_test.npz", num_agent=16, num_obs=3, nvar=11):
        data = np.load(path)

        self.primal_sol_x, self.primal_sol_y = data["primal_sol_x"].astype(np.float32), data["primal_sol_y"].astype(np.float32)
        self.x_init, self.y_init = data["x_init"].astype(np.float32), data["y_init"].astype(np.float32)
        self.x_fin, self.y_fin = data["x_fin"].astype(np.float32), data["y_fin"].astype(np.float32)
        self.x_obs, self.y_obs = data["x_obs"].astype(np.float32), data["y_obs"].astype(np.float32)

    def __len__(self):
        return self.x_init.shape[0]
    
    def __getitem__(self, idx):
        return (
            self.primal_sol_x[idx], self.primal_sol_y[idx],
            self.x_init[idx], self.y_init[idx],
            self.x_fin[idx], self.y_fin[idx],
            self.x_obs[idx], self.y_obs[idx],
        )
    

class MultiAgentDataset3DTest(Dataset):
    def __init__(self, path="/home/ims_simon/neural_multi_robot/training_scripts/dataset/box_data_10k_16_agents_with_obs_2d_test.npz", num_agent=16, num_obs=3, nvar=11):
        data = np.load(path)

        self.x_init, self.y_init, self.z_init = data["x_init"].astype(np.float32), data["y_init"].astype(np.float32), data["z_init"].astype(np.float32)
        self.x_fin, self.y_fin, self.z_fin = data["x_fin"].astype(np.float32), data["y_fin"].astype(np.float32), data["z_fin"].astype(np.float32)

    def __len__(self):
        return self.x_init.shape[0]
    
    def __getitem__(self, idx):
        return (
            self.x_init[idx], self.y_init[idx], self.z_init[idx],
            self.x_fin[idx], self.y_fin[idx], self.z_fin[idx]
        )


class MultiAgentDataset2DFlowSFLambda(Dataset):
    def __init__(self, path="./dataset/multi_robot_dataset.npz", num_agent=16, nvar=11):
        data = np.load(path)
        dtype = np.float32

        primal_x = data["primal_sol_x"].astype(dtype).reshape(-1, num_agent, nvar)
        primal_y = data["primal_sol_y"].astype(dtype).reshape(-1, num_agent, nvar)
        lambda_x = data["lambda_sol_x"].astype(dtype).reshape(-1, num_agent, nvar)
        lambda_y = data["lambda_sol_y"].astype(dtype).reshape(-1, num_agent, nvar)
        mask = self._filter_nans(primal_x, primal_y, lambda_x, lambda_y)

        self.primal_x, self.primal_y = primal_x[mask], primal_y[mask]
        self.lambda_x, self.lambda_y = lambda_x[mask], lambda_y[mask]

        self.x_fin, self.y_fin = data['x_fin'][mask].astype(dtype), data['y_fin'][mask].astype(dtype)
        self.x_init, self.y_init = data['x_init'][mask].astype(dtype), data['y_init'][mask].astype(dtype)
    
    def _filter_nans(self, primal_x, primal_y, lambda_x, lambda_y):
        primals = np.stack([primal_x, primal_y, lambda_x, lambda_y], axis=-1)
        mask = np.logical_not(np.any(np.isnan(primals), axis=(-1, -2, -3)))
        return mask

    def __len__(self):
        return self.primal_x.shape[0]
    
    def __getitem__(self, idx):
        return (
            self.x_init[idx], self.y_init[idx],
            self.x_fin[idx], self.y_fin[idx],
            np.stack([self.primal_x[idx], self.primal_y[idx]], axis=-1),
            np.stack([self.lambda_x[idx], self.lambda_y[idx]], axis=-1),
        )
    

class MultiAgentDataset2DFlowSF(Dataset):
    def __init__(self, path="./dataset/multi_robot_dataset.npz", num_agent=16, nvar=11):
        data = np.load(path)
        dtype = np.float32

        primal_x = data["primal_sol_x"].astype(dtype).reshape(-1, num_agent, nvar)
        primal_y = data["primal_sol_y"].astype(dtype).reshape(-1, num_agent, nvar)
        mask = self._filter_nans(primal_x, primal_y)

        self.primal_x, self.primal_y = primal_x[mask], primal_y[mask]
        self.x_fin, self.y_fin = data['x_fin'][mask].astype(dtype), data['y_fin'][mask].astype(dtype)
        self.x_init, self.y_init = data['x_init'][mask].astype(dtype), data['y_init'][mask].astype(dtype)
    
    def _filter_nans(self, primal_x, primal_y):
        primals = np.stack([primal_x, primal_y], axis=-1)
        mask = np.logical_not(np.any(np.isnan(primals), axis=(-1, -2, -3)))
        return mask

    def __len__(self):
        return self.primal_x.shape[0]
    
    def __getitem__(self, idx):
        return (
            self.x_init[idx], self.y_init[idx],
            self.x_fin[idx], self.y_fin[idx],
            np.stack([self.primal_x[idx], self.primal_y[idx]], axis=-1),
        )
    
    
class MultiAgentDataset2DTest(Dataset):
    def __init__(self, path="/home/ims_simon/neural_multi_robot/training_scripts/dataset/box_data_10k_16_agents_with_obs_2d_test.npz", num_agent=16, num_obs=3, nvar=11):
        data = np.load(path)

        self.x_init, self.y_init = data["x_init"].astype(np.float32), data["y_init"].astype(np.float32)
        self.x_fin, self.y_fin = data["x_fin"].astype(np.float32), data["y_fin"].astype(np.float32)

    def __len__(self):
        return self.x_init.shape[0]
    
    def __getitem__(self, idx):
        return (
            self.x_init[idx], self.y_init[idx],
            self.x_fin[idx], self.y_fin[idx]
        )
    

    
class MultiAgentTestDataset2DWithObstacles(Dataset):
    def __init__(self, path="./dataset/multi_robot_dataset.npz", num_agent=16, nvar=11, num_obs=8, btype=True):
        data = np.load(path)
        dtype = np.float32

        if btype:
            self.x_fin, self.y_fin = data['x_fin'].astype(dtype), data['y_fin'].astype(dtype)
            self.x_init, self.y_init = data['x_init'].astype(dtype), data['y_init'].astype(dtype)
            self.x_obs, self.y_obs = data['x_obs'].astype(dtype), data['y_obs'].astype(dtype)
        else:
            self.x_init, self.y_init = data["init_pos_data"].reshape(-1, 2, num_agent).transpose(1, 0, 2)
            self.x_fin, self.y_fin = data["fin_pos_data"].reshape(-1, 2, num_agent).transpose(1, 0, 2)
            self.x_obs, self.y_obs = data["obs_pos_data"].reshape(-1, 2, num_obs).transpose(1, 0, 2)

        self.vx_obs, self.vy_obs = np.zeros_like(self.x_obs).astype(dtype), np.zeros_like(self.y_obs).astype(dtype)
    
    def __len__(self):
        return self.x_fin.shape[0]
    
    def __getitem__(self, idx):
        return (
            np.stack([
                np.stack([self.x_init[idx], self.x_fin[idx]], axis=-1), 
                np.stack([self.y_init[idx], self.y_fin[idx]], axis=-1),
            ], axis=-2),
            np.stack([
                np.stack([self.x_obs[idx], self.vx_obs[idx]], axis=-1), 
                np.stack([self.y_obs[idx], self.vy_obs[idx]], axis=-1)
            ], axis=-2)
        )



class MultiAgentDataset2DWithObstacles(Dataset):
    def __init__(self, path="./dataset/multi_robot_dataset.npz", num_agent=16, nvar=11):
        data = np.load(path)
        dtype = np.float32

        primal_x = data["primal_sol_x"].astype(dtype).reshape(-1, num_agent, nvar)
        primal_y = data["primal_sol_y"].astype(dtype).reshape(-1, num_agent, nvar)
        mask = self._filter_nans(primal_x, primal_y)

        self.primal_x, self.primal_y = primal_x[mask], primal_y[mask]
        self.x_fin, self.y_fin = data['x_fin'][mask].astype(dtype), data['y_fin'][mask].astype(dtype)
        self.x_init, self.y_init = data['x_init'][mask].astype(dtype), data['y_init'][mask].astype(dtype)

        self.x_obs, self.y_obs = data['x_obs'][mask].astype(dtype), data['y_obs'][mask].astype(dtype)
        self.vx_obs, self.vy_obs = data['vx_obs'][mask].astype(dtype), data['vy_obs'][mask].astype(dtype)
    
    def _filter_nans(self, primal_x, primal_y):
        primals = np.stack([primal_x, primal_y], axis=-1)
        mask = np.logical_not(np.any(np.isnan(primals), axis=(-1, -2, -3)))
        return mask

    def __len__(self):
        return self.primal_x.shape[0]
    
    def __getitem__(self, idx):
        return (
            np.stack([self.primal_x[idx], self.primal_y[idx]], axis=-1),
            np.stack([
                np.stack([self.x_init[idx], self.x_fin[idx]], axis=-1), 
                np.stack([self.y_init[idx], self.y_fin[idx]], axis=-1),
            ], axis=-2),
            np.stack([
                np.stack([self.x_obs[idx], self.vx_obs[idx]], axis=-1), 
                np.stack([self.y_obs[idx], self.vy_obs[idx]], axis=-1)
            ], axis=-2)
        )
