import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
import warnings
warnings.filterwarnings('ignore')

# Настройка русских шрифтов для графиков
plt.rcParams['font.family'] = 'PT Astra Serif'
plt.rcParams['font.size'] = 10

# Определение сигнала
def signal(t):
    T = 16
    dc_offset = -5
    pulse_amplitude = 5
    t_mod = t % T
    if 1 <= t_mod <= 7:
        return dc_offset + pulse_amplitude
    else:
        return dc_offset

signal_vec = np.vectorize(signal)

# Параметры сигнала
T = 16
tau = 6
A = 5
A0 = -5

# Расчет коэффициентов Фурье
def calculate_fourier_coefficients(N):
    a0 = A0 + A * (tau / T)
    ak = []
    bk = []
    for k in range(1, N + 1):
        omega = 2 * np.pi * k / T
        ak_k = (2 * A / T) * integrate.quad(lambda t: np.cos(omega * t), 1, 7)[0]
        bk_k = (2 * A / T) * integrate.quad(lambda t: np.sin(omega * t), 1, 7)[0]
        ak.append(ak_k)
        bk.append(bk_k)
    return a0, np.array(ak), np.array(bk)

# Расчет для 10 гармоник
N_max = 10
a0, ak, bk = calculate_fourier_coefficients(N_max)

# Функция восстановления сигнала
def reconstruct_signal(t, a0, ak, bk, N):
    result = a0 * np.ones_like(t)
    omega0 = 2 * np.pi / T
    for k in range(1, N + 1):
        result += ak[k-1] * np.cos(k * omega0 * t) + bk[k-1] * np.sin(k * omega0 * t)
    return result

# 1. График исходного сигнала
plt.figure(figsize=(12, 5))
t_original = np.linspace(-16, 32, 1000)
s_original = signal_vec(t_original)
plt.plot(t_original, s_original, 'b-', linewidth=2)
plt.grid(True, alpha=0.3)
plt.xlabel('Время t, ед.')
plt.ylabel('Амплитуда S(t), ед.')
plt.title('График исходного периодического сигнала S₁(t)')
plt.xlim(-2, 20)
plt.ylim(-7, 2)
plt.tight_layout()
plt.savefig('fig1.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Спектры сигнала
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
k_values = np.arange(1, N_max + 1)

# Косинусный спектр
axes[0].stem(k_values, ak, basefmt=" ", linefmt='r-', markerfmt='ro')
axes[0].set_xlabel('Номер гармоники k')
axes[0].set_ylabel('Коэффициент aₖ')
axes[0].set_title('Косинусный спектр сигнала')
axes[0].grid(True, alpha=0.3)
axes[0].set_xticks(k_values)

# Синусный спектр
axes[1].stem(k_values, bk, basefmt=" ", linefmt='g-', markerfmt='go')
axes[1].set_xlabel('Номер гармоники k')
axes[1].set_ylabel('Коэффициент bₖ')
axes[1].set_title('Синусный спектр сигнала')
axes[1].grid(True, alpha=0.3)
axes[1].set_xticks(k_values)

plt.tight_layout()
plt.savefig('fig2.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Восстановление сигнала с разным количеством гармоник
fig, axes = plt.subplots(5, 2, figsize=(8, 16))
axes = axes.flatten()
t_reconstruct = np.linspace(-2, 20, 500)
s_original_plot = signal_vec(t_reconstruct)

for idx, N in enumerate(range(1, 11)):
    s_reconstructed = reconstruct_signal(t_reconstruct, a0, ak, bk, N)
    axes[idx].plot(t_reconstruct, s_original_plot, 'b-', alpha=0.5, linewidth=1, label='Исходный')
    axes[idx].plot(t_reconstruct, s_reconstructed, 'r-', linewidth=1.5, label=f'N={N}')
    axes[idx].grid(True, alpha=0.3)
    axes[idx].set_xlim(-1, 12)
    axes[idx].set_ylim(-7, 2)
    axes[idx].set_title(f'{N} гармоник')
    axes[idx].legend(fontsize=8)
    axes[idx].set_xlabel('Время t, ед.')
    axes[idx].set_ylabel('Амплитуда, ед.')

plt.suptitle('Восстановление сигнала рядом Фурье', fontsize=14)
plt.tight_layout()
plt.savefig('fig3.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Анализ ошибок
N_values = np.arange(1, 21)
errors = []  # MSE
rmse_errors = []  # RMSE
relative_errors = []  # Относительная ошибка в %
t_error = np.linspace(-2, 20, 1000)
s_original_error = signal_vec(t_error)

# Вычисляем размах сигнала для относительной ошибки
signal_range = np.max(s_original_error) - np.min(s_original_error)  # от -5 до 0 = 5

for N in N_values:
    if N <= N_max:
        s_reconstructed = reconstruct_signal(t_error, a0, ak, bk, N)
    else:
        _, ak_new, bk_new = calculate_fourier_coefficients(N)
        s_reconstructed = reconstruct_signal(t_error, a0, ak_new, bk_new, N)
    
    # MSE (среднеквадратичная ошибка)
    mse = np.mean((s_original_error - s_reconstructed) ** 2)
    errors.append(mse)
    
    # RMSE (корень из среднеквадратичной ошибки)
    rmse = np.sqrt(mse)
    rmse_errors.append(rmse)
    
    # Относительная ошибка в процентах (RMSE / размах сигнала * 100%)
    relative_error = (rmse / signal_range) * 100
    relative_errors.append(relative_error)

plt.figure(figsize=(10, 6))
plt.semilogy(N_values, errors, 'bo-', linewidth=2, markersize=8)
plt.grid(True, alpha=0.3)
plt.xlabel('Количество гармоник N')
plt.ylabel('Среднеквадратичная ошибка (СКО)')
plt.title('Зависимость ошибки разложения от количества гармоник')
plt.xticks(N_values)
plt.tight_layout()
plt.savefig('fig4.png', dpi=300, bbox_inches='tight')
plt.close()

# Сохранение данных для отчета
np.savetxt('mse.txt', 
           np.column_stack([np.arange(1, 21), errors, rmse_errors, relative_errors]),
           header=r'$N$ & СКО & $\sqrt{\text{СКО}} $ & Относительная ошибка, \% \\', 
           fmt='%d & %.3f & %.3f & %.2f \\\\')

np.savetxt('fft.txt', 
           np.column_stack([np.arange(1, N_max+1), ak, bk]),
           header=r'$k$ & $a_k$ & $b_k$  \\', 
           fmt='%d & %.3f & %.3f \\\\')