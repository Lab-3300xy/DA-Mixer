import torch
import torch.nn as nn
import torch.fft

from layers.LinearBlock import LinearBlock

class FourierProcessor(nn.Module):
    def __init__(self, channel, time_steps, hidden_dim=None):

        super().__init__()
        self.time_steps = time_steps
        self.hidden_dim = hidden_dim or time_steps


        # Amplitude Processing Layer
        self.amplitude_linear = LinearBlock(time_steps, self.hidden_dim)
        self.amplitude_linear_out = LinearBlock(channel, self.hidden_dim)


        # Phase Processing Layer
        self.phase_linear = LinearBlock(time_steps, self.hidden_dim)
        self.phase_linear_out = LinearBlock(channel, time_steps)


    def forward(self, x):

        b, n, m = x.shape


        x_fft = torch.fft.fft(x, dim=-1)

        amplitude = torch.abs(x_fft)
        phase = torch.angle(x_fft)




        amp_features = self.amplitude_linear(amplitude).transpose(1,2)
        amp_features = self.amplitude_linear_out(amp_features).transpose(1,2)
        amplitude_out = torch.abs(amp_features)

        phase_features = self.phase_linear(phase).transpose(1,2)
        phase_features = self.phase_linear_out(phase_features).transpose(1,2)


        real_part = amplitude_out * torch.cos(phase_features)
        imag_part = amplitude_out * torch.sin(phase_features)


        x_fft_reconstructed = torch.complex(real_part, imag_part)
        x_fft_reconstructed = x_fft_reconstructed.view(b, n, m)

        x_reconstructed = torch.fft.ifft(x_fft_reconstructed, dim=-1)


        return torch.abs(x_reconstructed)
