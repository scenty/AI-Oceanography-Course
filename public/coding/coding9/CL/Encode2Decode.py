#from convLSTM_cell import ConvLSTMCell
#from mdls.sa_convlstm import SAConvLSTM
import torch
import torch.nn as nn
from CL.ConditionTime import ConditionTime
from CL.TimeDistributed import TimeDistributed
from CL.DownSampler import DownSampler
from CL.UpSampler import UpSampler

class Encode2Decode_convLSTM_MultiStep(nn.Module):  # convlstm for spatiotemporal prediction model
    def __init__(self, params):
        super(Encode2Decode_convLSTM_MultiStep, self).__init__()
        # hyperparams
        self.cells, self.bns, self.decoderCells = [], [], []
        self.n_layers = params['n_layers']
        self.input_window_size = params['input_window_size']
        self.output_window_size = params['output_window_size']
        self.img_encode = DownSampler(params)
        self.img_decode = UpSampler(params)

        for i in range(params['n_layers']):
            params['input_dim'] == params['hidden_dim'] if i == 0 else params['hidden_dim']
            params['hidden_dim'] == params['hidden_dim']
            self.cells.append(ConvLSTMCell(params))
            #self.bns.append(nn.LayerNorm((params['hidden_dim'], 16, 16)))  # Use layernorm

        self.cells = nn.ModuleList(self.cells)        
        self.image_encoder = TimeDistributed(self.img_encode, low_mem=True)
        self.image_decoder = TimeDistributed(self.img_decode, low_mem=True) #
    def forward(self, x, hidden=None):

        # x = self.ct(x, fstep=0)
        x = self.image_encoder(x)
        #print(x.shape)
        if hidden == None:
            hidden = self.init_hidden(x)

        total_steps = self.input_window_size + self.output_window_size - 1

        for i, cell in enumerate(self.cells):
            out_layer = []
            hid = hidden[i]
            for t in range(total_steps):
                if t < self.input_window_size:
                    input_ = x[:, t]
                else:
                    input_ = out_layer[t - 1]
                #print(input_.shape)
                out, hid = cell(input_, hid)
                #print(out.shape)
                out_layer.append(out) 
                
            out_layer = torch.stack(out_layer, dim=1)  # output predictions
            #x = out_layer

        res0 = out_layer[:, self.output_window_size * -1:]
        #print(res0.shape)
        out = self.image_decoder(res0)
        return out

    def init_hidden(self, inputs):
        states = []
        batch_size, _, _, height, width = inputs.size()
        for i in range(self.n_layers):
            states.append(self.cells[i].init_hidden(batch_size, (height, width)))
        return states

class Encode2Decode_SATianchi_MultiStep(nn.Module):  # self-attention convlstm for spatiotemporal prediction model
    def __init__(self, params):
        super(Encode2Decode_SATianchi_MultiStep, self).__init__()
        # hyperparams
        self.cells, self.bns, self.decoderCells = [], [], []
        self.n_layers = params['n_layers']
        self.input_window_size = params['input_window_size']
        self.output_window_size = params['output_window_size']
        self.img_encode = DownSampler(params)
        self.img_decode = UpSampler(params)

        for i in range(params['n_layers']):
            params['input_dim'] == params['hidden_dim'] if i == 0 else params['hidden_dim']
            params['hidden_dim'] == params['hidden_dim']
            self.cells.append(SAConvLSTM(params))
            self.bns.append(nn.LayerNorm((params['hidden_dim'], 16, 16)))  # Use layernorm
        self.SAmodel = SAConvLSTM(params)
        self.cells = nn.ModuleList(self.cells)

        self.bns = nn.ModuleList(self.bns)
        self.decoderCells = nn.ModuleList(self.decoderCells)

        # Linear
        self.decode_conv = nn.Conv2d(in_channels=self.output_window_size,
                                     out_channels=self.output_window_size,
                                     kernel_size=(3, 3),
                                     padding=(1, 1))

        self.ct = ConditionTime(params['output_dim'])
        self.image_encoder = TimeDistributed(self.img_encode, low_mem=True)
        self.image_decoder = TimeDistributed(self.img_decode, low_mem=True) #

    def forward(self, x):

        # x = self.ct(x, fstep=0)
        x = self.image_encoder(x)
        res0 = self.SAmodel(x)
        out = self.image_decoder(res0)

        # for multi var output
        # var0 = self.decode_conv(out[:, :, 0, :])
        # var1 = self.decode_conv(out[:, :, 1, :])
        # var2 = self.decode_conv(out[:, :, 2, :])
        #
        # out = torch.stack([var0, var1, var2], dim=2)

        return torch.tanh(out)



class Encode2Decode_SAconvLSTM_MultiStep(nn.Module):  # self-attention convlstm for spatiotemporal prediction model
    def __init__(self, params):
        super(Encode2Decode_SAconvLSTM_MultiStep, self).__init__()
        # hyperparams
        self.cells, self.bns, self.decoderCells = [], [], []
        self.n_layers = params['n_layers']
        self.input_window_size = params['input_window_size']
        self.output_window_size = params['output_window_size']
        self.device = params['device']
        self.img_encode = DownSampler(params)
        self.img_decode = UpSampler(params)

        for i in range(params['n_layers']):
            params['input_dim'] == params['hidden_dim'] if i == 0 else params['hidden_dim']
            params['hidden_dim'] == params['hidden_dim']
            self.cells.append(SA_Convlstm_cell(params))
            self.bns.append(nn.LayerNorm((params['hidden_dim'], 16, 16)))  # Use layernorm

        self.cells = nn.ModuleList(self.cells)

        self.bns = nn.ModuleList(self.bns)
        self.decoderCells = nn.ModuleList(self.decoderCells)

        # Linear
        self.decode_conv = nn.Conv2d(in_channels=self.output_window_size,
                                     out_channels=self.output_window_size,
                                     kernel_size=(3, 3),
                                     padding=(1, 1))

        self.ct = ConditionTime(params['output_dim'])
        self.image_encoder = TimeDistributed(self.img_encode, low_mem=True)
        self.image_decoder = TimeDistributed(self.img_decode, low_mem=True) #

    def forward(self, x, hidden=None):

        # x = self.ct(x, fstep=0)
        x = self.image_encoder(x)
        if hidden == None:
            hidden = self.init_hidden(x)

        total_steps = self.input_window_size + self.output_window_size - 1

        for i, cell in enumerate(self.cells):
            out_layer = []
            hid = hidden[i]
            for t in range(total_steps):
                if t < self.input_window_size:
                    input_ = x[:, t]
                else:
                    input_ = out_layer[t - 1]
                out, hid = cell(input_, hid)
                out_layer.append(out)
            out_layer = torch.stack(out_layer, dim=1)  # output predictions
            x = out_layer

        res0 = out_layer[:, self.output_window_size * -1:]

        out = self.image_decoder(res0)

        # for multi var output
        # var0 = self.decode_conv(out[:, :, 0, :])
        # var1 = self.decode_conv(out[:, :, 1, :])
        # var2 = self.decode_conv(out[:, :, 2, :])
        #
        # out = torch.stack([var0, var1, var2], dim=2)

        return torch.tanh(out)

    def init_hidden(self, inputs):
        states = []
        batch_size, _, _, height, width = inputs.size()
        for i in range(self.n_layers):
            states.append(self.cells[i].init_hidden(batch_size, (height, width)))
        return states



class ConvLSTMCell(nn.Module):

    def __init__(self, params, bias=True):
        """
        Initialize ConvLSTM cell.
        Parameters
        ----------
        input_dim: int
            Number of channels of input tensor.
        hidden_dim: int
            Number of channels of hidden state.
        kernel_size: (int, int)
            Size of the convolutional kernel.
        bias: bool
            Whether or not to add the bias.
        """

        super(ConvLSTMCell, self).__init__()

        self.kernel_size = params['kernel_size']
        self.h_channels = params['hidden_dim']
        self.in_channels = params['hidden_dim']
        self.device = params['device']
        padding = params['padding']

        self.conv = nn.Conv2d(in_channels=self.in_channels + self.h_channels,
                              out_channels=4 * self.h_channels,
                              kernel_size=self.kernel_size,
                              padding=padding,
                              bias=bias)
        
    def forward(self, input_tensor, cur_state):

        h_cur, c_cur = cur_state
        
        combined = torch.cat([input_tensor, h_cur], dim=1)  # concatenate along channel axis

        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.h_channels, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, (h_next, c_next)

    def init_hidden(self, batch_size, image_size):
        height, width = image_size
        
        return (torch.zeros(batch_size, self.h_channels, height, width).to(self.device),
                torch.zeros(batch_size, self.h_channels, height, width).to(self.device))
        
#         return (torch.zeros(batch_size, self.h_channels, height, width, device=self.conv.weight.device),
#                 torch.zeros(batch_size, self.h_channels, height, width, device=self.conv.weight.device))

