import numpy as np


class FiniteHorizonLQR(object):

    def __init__(self, A, B, C, Q, R, Qf, parms, H):
        self.A = A
        self.B = B
        self.C = C
        self.Q = Q
        self.R = R
        self.Rinv = np.linalg.inv(R)
        self.Qf = Qf

        self.dt = parms["dt"]
        self.horizon = H

        self.z_des = None
        self.active = 1
        self.final_cost = 0
        
        # Cache for precomputed gains
        self._cached_K = None
        self._cached_G = None
        self._cached_q = None

    def set_target_state(self, z_des):
        self.z_des = z_des
        # Invalidate cache when target changes
        self._cached_K = None
        self._cached_G = None
        self._cached_q = None

    def precompute_gains(self):
        """Precompute all gains once"""
        if self._cached_K is not None:
            return self._cached_K, self._cached_G, self._cached_q
        
        K, G, q = self.get_control_gains_dummy()
        self._cached_K = K
        self._cached_G = G
        self._cached_q = q
        return K, G, q

    def get_control_gains(self):
        Q_x = self.C.T @ self.Q @ self.C #N*N
        Qf_x = self.C.T @ self.Qf @ self.C #N*N

        P = [None] * self.horizon
        P[-1] = Qf_x.copy() #N*N
        K = [None] * (self.horizon) 
        # r = [None] * (self.horizon)
        K[-1] = self.Rinv.dot(self.B.T.dot(P[-1])) #m*N
        # r[-1] = Qf_x.dot(self.x_des*0.0) #N*1
        for i in reversed(range(1, self.horizon)):
            PB = np.dot(P[i], self.B) #N*m
            BP = np.dot(self.B.T, P[i]) #m*N
            PBRB = np.dot(PB, np.dot(self.Rinv, self.B.T)) #N*N
            Pdot = - (np.dot(self.A.T, P[i]) + np.dot(P[i], self.A) - np.dot(np.dot(PB, self.Rinv), BP) + Q_x) #N*N
            # rdot = -(self.A.T.dot(r[i]) - Q_x.dot(self.x_des) - PBRB.dot(r[i])) #N*1
            P[i-1] = P[i] - Pdot*self.dt
            K[i-1] = self.Rinv.dot(self.B.T.dot(P[i])) #m*N
            # r[i-1] = r[i] - rdot*self.dt
        return K
    
    def get_control_gains_dummy(self):
        Q_x = self.C.T @ self.Q @ self.C #N*N
        Qf_x = self.C.T @ self.Qf @ self.C #N*N

        P = [None] * self.horizon
        s = [None] * self.horizon

        K = [None] * (self.horizon-1)
        G = [None] * (self.horizon-1)
        q = [None] * (self.horizon-1)
        d = [None] * (self.horizon-1)

        P[-1] = Qf_x.copy() #N*N
        s[-1] = np.zeros((self.A.shape[0],1))
         
        # K[-1] = self.Rinv.dot(self.B.T.dot(P[-1])) #m*N
        for i in reversed(range(1, self.horizon)):
            G[i-1] = self.R + self.B.T @ P[i] @ self.B
            K[i-1] = np.linalg.inv(G[i-1]) @ self.B.T @ P[i] @ self.A
            d[i-1] = self.A @ self.z_des[:,i-1].reshape(-1,1) - self.z_des[:,i].reshape(-1,1)
            q[i-1] = self.B.T @ (P[i] @ d[i-1] + s[i])
            

            P[i-1] = Q_x + self.A.T @ P[i] @ self.A - self.A.T @ P[i] @ self.B @ np.linalg.inv(G[i-1]) @ self.B.T @ P[i] @ self.A
            s[i-1] = self.A.T @ (P[i] @ d[i-1] + s[i]) - self.A.T @ P[i] @ self.B @ np.linalg.inv(G[i-1]) @ q[i-1]
            # P[i-1] = self.A.T @ P[i] @ self.A + Q_x - self.A.T @ P[i] @ self.B @ np.linalg.inv(self.R + self.B.T @ P[i] @ self.B) @ self.B.T @ P[i] @ self.A
            # K[i-1] = np.linalg.inv(self.R + self.B.T @ P[i] @ self.B) @ self.B.T @ P[i] @ self.A #m*N
        return K, G, q

    def __call__(self, z, i):
        # Use cached gains if available
        if self._cached_K is None:
            self.precompute_gains()
        
        K, G, q = self._cached_K, self._cached_G, self._cached_q
        u = -K[i] @ (z - self.z_des[:,i]).reshape(-1,1) - np.linalg.inv(G[i]) @ q[i]
        return u.reshape(-1)
    
    def get_linearization_from_trajectory(self):
        if self._cached_K is None:
            self.precompute_gains()
        return [-k for k in self._cached_K]
