import torch

from torch import nn

'''
2D variant of positional encoding from attention is all you need
encode height and width seperately, then stack them
'''
class PositionalEncoding2D(nn.Module):

    def __init__(self, num_features=64, timescale=10000):

        super().__init__()

        hidden_dim = num_features // 2
        sin_freq = torch.arange(0, hidden_dim, 2.0) / hidden_dim
        cos_freq = torch.arange(1, hidden_dim, 2.0) / hidden_dim

        self.sin_freq = 1 / (timescale ** sin_freq)
        self.cos_freq = 1 / (timescale ** cos_freq)

        self.encoding = None

        self.num_features = num_features
        self.hidden_dim   = num_features // 2

    def init_encoding(self, h, w, tensor_type):

        x = torch.arange(0, w)
        y = torch.arange(0, h)

        sin_emb_x = torch.sin(torch.einsum('i,d->di', x, self.sin_freq))
        cos_emb_x = torch.cos(torch.einsum('i,d->di', x, self.cos_freq))
        sin_emb_y = torch.sin(torch.einsum('i,d->di', y, self.sin_freq))
        cos_emb_y = torch.cos(torch.einsum('i,d->di', y, self.cos_freq))

        self.encoding = torch.zeros(1, self.num_features, h, w)

        start, end = 0, self.hidden_dim
        self.encoding[:, start:end:2, :, :] = sin_emb_x.unsqueeze(1)
        self.encoding[:, start+1:end:2, :, :] = cos_emb_x.unsqueeze(1)

        start, end = self.hidden_dim, self.num_features
        self.encoding[:, start:end:2, :, :] = sin_emb_y.unsqueeze(2)
        self.encoding[:, start+1:end:2, :, :] = cos_emb_y.unsqueeze(2)

        self.encoding = self.encoding.type(tensor_type)

    def forward(self, x):

        b, c, h, w = x.shape

        assert c == self.num_features

        if self.encoding is None:
            self.init_encoding(h, w, x.type())

        _, _, eh, ew = self.encoding.shape

        if eh != h or ew != w:
            self.init_encoding(h, w, x.type())

        return x + self.encoding
