import torch
import numpy as np
from core.koopman_core import KoopDNN,KoopmanNet,KoopmanNetCtrl

class KoopmanOperator():

    def __init__(self, parms, koop_model, A, B, C):
        self.koop_model = koop_model
        self.parms = parms
        # Koopman model parameters
        self.A = A
        self.B = B
        self.C = C

    def model_matricies(self):
    
        return self.A, self.B, self.C
    
    def lifting(self, x):
        first_obs_const = self.parms['first_obs_const']
        override_C = self.parms['override_C']
        if first_obs_const == 1:
            if override_C:
                Z = np.concatenate((np.ones((1,)),x,self.koop_model.net.encode_forward_(torch.from_numpy(x).float()).detach().numpy()))
            else:
                Z = np.concatenate((np.ones((1,)),self.koop_model.net.encode_forward_(torch.from_numpy(x).float()).detach().numpy()))
        else:
            if override_C:
                Z = np.concatenate((x,self.koop_model.net.encode_forward_(torch.from_numpy(x).float()).detach().numpy()))
            else:
                Z = (self.koop_model.net.encode_forward_(torch.from_numpy(x).float()).detach().numpy())
        return Z

    def eval_next(self, z, u, t = None):
        """
        computes z_k+1
        :param z: current state
        :param u: control input
        :return:
        """
        return self.A @ z + self.B @ u

    def get_linearization(self):
        """
        this computes the linearization matrix of the dynamics
        :return: A_lin, B_lin
        """
        A_lin = self.A.toarray()
        B_lin = self.B.toarray()

        return A_lin, B_lin

    def simulate(self, z, H, action_schedule = None, policy = None):

        trajectory = [z.copy()]
        actions = []
        for i in range(H-1):
            if policy is not None:
                action = policy(z,i) #gives ctrl
                actions.append(action.copy())
            if action_schedule is not None:
                action = action_schedule[i]
            z = self.eval_next(z, action)
            trajectory.append(z.copy())
        return trajectory, actions

    def lifting_batch(self, x_batch):
        """
        Batch process multiple states at once
        x_batch: (state_dim, H) - multiple states as columns
        Returns: (N_lift, H) - lifted states as columns
        """
        first_obs_const = self.parms['first_obs_const']
        override_C = self.parms['override_C']
        
        # Convert to (H, state_dim) for batch processing
        x_tensor = torch.from_numpy(x_batch.T).float()
        
        # Single batch forward pass through encoder
        z_encoded = self.koop_model.net.encode_forward_(x_tensor).detach().numpy()
        
        # Reconstruct lifted states
        H = x_batch.shape[1]
        if first_obs_const == 1:
            if override_C:
                # (H, 1+state_dim+encoded_dim)
                Z = np.concatenate([
                    np.ones((H, 1)),
                    x_batch.T,  # (H, state_dim)
                    z_encoded   # (H, encoded_dim)
                ], axis=1)
            else:
                Z = np.concatenate([
                    np.ones((H, 1)),
                    z_encoded
                ], axis=1)
        else:
            if override_C:
                Z = np.concatenate([x_batch.T, z_encoded], axis=1)
            else:
                Z = z_encoded
        
        return Z.T  # (N_lift, H)



