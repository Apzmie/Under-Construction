import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter 


class BatchRenorm1d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.01, ratio_max=3.0, differ_max=5.0, warmup_steps=100_000):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.ratio_max = ratio_max
        self.differ_max = differ_max
        self.warmup_steps = warmup_steps

        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("update_step", torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        if self.training:
            batch_mean = x.mean(dim=0)
            batch_var = x.var(dim=0, correction=0)
            x_norm = (x - batch_mean) / torch.sqrt(batch_var + self.eps)

            with torch.no_grad():
                running_std = torch.sqrt(self.running_var + self.eps)
                batch_std = torch.sqrt(batch_var + self.eps)

                if self.warmup_steps > 0:
                    progress = min(1.0, float(self.update_step.item()) / float(self.warmup_steps))
                else:
                    progress = 1.0

                r_max = 1.0 + progress * (self.ratio_max - 1.0)
                d_max = progress * self.differ_max

                ratio = torch.clamp(batch_std / running_std, 1.0 / r_max, r_max)
                differ = torch.clamp((batch_mean - self.running_mean) / running_std, -d_max, d_max)

                self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * batch_mean
                self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * batch_var
                self.update_step += 1

            x_norm = x_norm * ratio + differ
        else:
            x_norm = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)

        return self.weight * x_norm + self.bias


class WeightNormLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, eps=1e-8):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.eps = eps
        
        self.weight_v = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight_v, a=np.sqrt(5))
        
        with torch.no_grad():
            init_norm = torch.linalg.norm(self.weight_v, dim=1, keepdim=True)
            
        self.weight_g = nn.Parameter(init_norm.clone())
        
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
            bound = 1 / np.sqrt(in_features)
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)
            
    def forward(self, x):
        v_norm = torch.linalg.norm(self.weight_v, dim=1, keepdim=True)
        w = self.weight_g * (self.weight_v / (v_norm + self.eps))
        
        return F.linear(x, w, self.bias)
     
                               
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.fc1 = WeightNormLinear(state_dim, hidden_dim)
        self.brn1 = BatchRenorm1d(hidden_dim)
        self.fc2 = WeightNormLinear(hidden_dim, hidden_dim)
        self.brn2 = BatchRenorm1d(hidden_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, state):
        x = F.silu(self.fc1(state))
        x = self.brn1(x)
        x = F.silu(self.fc2(x))
        x = self.brn2(x)       
        mean = self.mean(x)       
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, -20, 2)
        
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()       
        dist = torch.distributions.Normal(mean, std)
        raw_action = dist.rsample()
        action = torch.tanh(raw_action)

        log_prob = dist.log_prob(raw_action)
        log_prob = log_prob - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob
        
    def deterministic(self, state):
        mean, _ = self.forward(state)
        action = torch.tanh(mean)
        return action
        

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.fc1 = WeightNormLinear(state_dim + action_dim, hidden_dim)
        self.brn1 = BatchRenorm1d(hidden_dim)
        self.fc2 = WeightNormLinear(hidden_dim, hidden_dim)
        self.brn2 = BatchRenorm1d(hidden_dim)
        self.q = nn.Linear(hidden_dim, 1)
        
    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        x = F.silu(self.fc1(x))
        x = self.brn1(x)
        x = F.silu(self.fc2(x))
        x = self.brn2(x)
        q = self.q(x)
        return q
        
        
def make_split_decay_optimizer(model, lr, wn_decay=0.0, other_decay=1e-2):
    wn_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("fc1.", "fc2.")):
            wn_params.append(param)
        else:
            other_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": wn_params, "weight_decay": wn_decay},
            {"params": other_params, "weight_decay": other_decay},
        ],
        lr=lr,
    )


class Agent:
    def __init__(self, state_dim, action_dim, lr=3e-4, policy_delay=1):
        self.actor = Actor(state_dim, action_dim)
        self.critic1 = Critic(state_dim, action_dim)
        self.critic2 = Critic(state_dim, action_dim)

        self.actor_optimizer = make_split_decay_optimizer(self.actor, lr=lr)
        self.critic1_optimizer = make_split_decay_optimizer(self.critic1, lr=lr)
        self.critic2_optimizer = make_split_decay_optimizer(self.critic2, lr=lr)

        self.log_alpha = nn.Parameter(torch.zeros(1))
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)

        self.target_entropy = -action_dim

        self.policy_delay = policy_delay
        self.update_step = 0

    def update(self, batch, gamma=0.99):
        self.update_step += 1
        
        state = torch.FloatTensor(batch['state'])
        action = torch.FloatTensor(batch['action'])
        reward = torch.FloatTensor(batch['reward'])
        next_state = torch.FloatTensor(batch['next_state'])
        done = torch.FloatTensor(batch['done'])
        
        #==========================================
        
        self.actor.eval()
        
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_state)
            
        cat_state = torch.cat([state, next_state], dim=0)
        cat_action = torch.cat([action, next_action], dim=0)
        
        all_q1 = self.critic1(cat_state, cat_action)
        all_q2 = self.critic2(cat_state, cat_action)
        
        q1, next_q1 = torch.chunk(all_q1, 2, dim=0)
        q2, next_q2 = torch.chunk(all_q2, 2, dim=0)
        
        with torch.no_grad():
            next_q = torch.min(next_q1, next_q2)
            alpha = self.log_alpha.exp()
            target_q = reward + gamma * (1.0 - done) * (next_q - alpha * next_log_prob)
       
        critic1_loss = F.mse_loss(q1, target_q)
        critic2_loss = F.mse_loss(q2, target_q) 
       
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()
        
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()
        
        self.actor.train()
        
        #==========================================
        
        if self.update_step % self.policy_delay == 0:
            self.critic1.eval()
            self.critic2.eval()
        
            for p in self.critic1.parameters():
                p.requires_grad = False
            for p in self.critic2.parameters():
                p.requires_grad = False
        
            action_new, log_prob = self.actor.sample(state)
        
            q1_new = self.critic1(state, action_new)
            q2_new = self.critic2(state, action_new)
            q_new = torch.min(q1_new, q2_new)
        
            alpha = self.log_alpha.exp().detach()    
            actor_loss = -(q_new - alpha * log_prob).mean()
        
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
        
            for p in self.critic1.parameters():
                p.requires_grad = True
            for p in self.critic2.parameters():
                p.requires_grad = True
            
            self.critic1.train()
            self.critic2.train()
        
            #==========================================

            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()

            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
        
        return {
            "critic1_loss": critic1_loss.item(),
            "critic2_loss": critic2_loss.item(),
            "alpha": self.log_alpha.exp().item(),
        }
        
    def save_checkpoint(self, path, buffer):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),

            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic1_optimizer": self.critic1_optimizer.state_dict(),
            "critic2_optimizer": self.critic2_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),

            "log_alpha": self.log_alpha.detach().cpu(),

            "replay_buffer": {
                "state": buffer.state,
                "action": buffer.action,
                "reward": buffer.reward,
                "next_state": buffer.next_state,
                "done": buffer.done,
                "ptr": buffer.ptr,
                "size": buffer.size,
            },
        }, path)

    def load_checkpoint(self, path, buffer):
        ckpt = torch.load(path)

        self.actor.load_state_dict(ckpt["actor"])
        self.critic1.load_state_dict(ckpt["critic1"])
        self.critic2.load_state_dict(ckpt["critic2"])

        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic1_optimizer.load_state_dict(ckpt["critic1_optimizer"])
        self.critic2_optimizer.load_state_dict(ckpt["critic2_optimizer"])
        self.alpha_optimizer.load_state_dict(ckpt["alpha_optimizer"])

        with torch.no_grad():
            self.log_alpha.copy_(ckpt["log_alpha"])

        buffer.state = ckpt["replay_buffer"]["state"]
        buffer.action = ckpt["replay_buffer"]["action"]
        buffer.reward = ckpt["replay_buffer"]["reward"]
        buffer.next_state = ckpt["replay_buffer"]["next_state"]
        buffer.done = ckpt["replay_buffer"]["done"]
        buffer.ptr = ckpt["replay_buffer"]["ptr"]
        buffer.size = ckpt["replay_buffer"]["size"]
        
        
class ReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size=int(1e6), batch_size=256):
        self.max_size = max_size
        self.batch_size = batch_size
        self.ptr = 0
        self.size = 0

        self.state = np.zeros((max_size, state_dim), dtype=np.float32)
        self.next_state = np.zeros((max_size, state_dim), dtype=np.float32)
        self.action = np.zeros((max_size, action_dim), dtype=np.float32)
        self.reward = np.zeros((max_size, 1), dtype=np.float32)
        self.done = np.zeros((max_size, 1), dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.reward[self.ptr] = reward
        self.next_state[self.ptr] = next_state
        self.done[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self):
        idx = np.random.randint(0, self.size, size=self.batch_size)

        return {
            "state": self.state[idx],
            "action": self.action[idx],
            "reward": self.reward[idx],
            "next_state": self.next_state[idx],
            "done": self.done[idx],
        }
