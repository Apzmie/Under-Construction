class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.brn1 = BatchRenorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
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
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.brn1 = BatchRenorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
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
        
        
class Agent:
    def __init__(self, state_dim, action_dim, lr=3e-4, policy_delay=1):
        self.actor = Actor(state_dim, action_dim)
        self.critic1 = Critic(state_dim, action_dim)
        self.critic2 = Critic(state_dim, action_dim)
        
        self.actor_optimizer = torch.optim.AdamW(self.actor.parameters(), lr=lr)
        self.critic1_optimizer = torch.optim.AdamW(self.critic1.parameters(), lr=lr)
        self.critic2_optimizer = torch.optim.AdamW(self.critic2.parameters(), lr=lr)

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
