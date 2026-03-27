import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftshift, ifft
import matplotlib.font_manager as fm

# Настройка русских шрифтов для графиков
plt.rcParams['font.family'] = 'PT Astra Serif'
plt.rcParams['font.size'] = 10

# Сигнал 1: кусочно-линейный (0,0)-(2,0)-(2,4)-(7,4)-(7,11)-(12,11)-(12,6)-(17,6)-(17,0)-(20,0)
points1 = [(0,0), (2,0), (2,4), (7,4), (7,11), (12,11), (12,6), (17,6), (17,0), (20,0)]
t1 = np.array([p[0] for p in points1])
u1 = np.array([p[1] for p in points1])

# Сигнал 2: кусочно-линейный (0,0)-(3,0)-(6,4)-(12,9)-(18,0)-(20,0)
points2 = [(0,0), (3,0), (6,4), (12,9), (18,0), (20,0)]
t2 = np.array([p[0] for p in points2])
u2 = np.array([p[1] for p in points2])

# Функция для создания непрерывного сигнала (линейная интерполяция)
def create_signal(t_points, u_points, t_sampling):
    return np.interp(t_sampling, t_points, u_points)

# Параметры времени
T_total = 20.0
fs_analog = 1000  # высокая частота для аналогового представления
t_analog = np.linspace(0, T_total, int(T_total*fs_analog))

u1_analog = create_signal(t1, u1, t_analog)
u2_analog = create_signal(t2, u2, t_analog)

# 1. Построение временных диаграмм сигналов
plt.figure(figsize=(10, 4))
plt.plot(t_analog, u1_analog, label='Сигнал 1', linewidth=1.5)
plt.plot(t_analog, u2_analog, label='Сигнал 2', linewidth=1.5)
plt.xlabel('Время, с')
plt.ylabel('Амплитуда')
plt.xticks(np.arange(0, 20+1))
plt.yticks(np.arange(0, 12+1))
plt.title('Исходные импульсные сигналы')
plt.grid(True)
plt.legend()
plt.savefig('fig1.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Спектральная плотность через FFT
# Для сигнала 1
n_fft = 8192
U1_fft = fft(u1_analog, n_fft) * (t_analog[1] - t_analog[0])  # нормировка
freq = np.fft.fftfreq(n_fft, d=t_analog[1]-t_analog[0])
freq_pos = freq[:n_fft//2]
U1_mod = np.abs(U1_fft[:n_fft//2])
U1_phase = np.angle(U1_fft[:n_fft//2])

plt.figure(figsize=(12, 8))
plt.subplot(2,1,1)
plt.plot(freq_pos, U1_mod, linewidth=1.5)
plt.xlabel('Частота, Гц')
plt.ylabel('|S(f)|')
plt.title('Модуль спектральной плотности (сигнал 1)')
plt.grid(True)
plt.xlim(0, 20)

plt.subplot(2,1,2)
plt.plot(freq_pos, U1_phase, linewidth=1.5)
plt.xlabel('Частота, Гц')
plt.ylabel('arg(S(f)), рад')
plt.title('Аргумент спектральной плотности (сигнал 1)')
plt.grid(True)
plt.xlim(0, 20)
plt.tight_layout()
plt.savefig('fig2.png', dpi=300, bbox_inches='tight')
plt.close()

# Для сигнала 2
U2_fft = fft(u2_analog, n_fft) * (t_analog[1] - t_analog[0])
U2_mod = np.abs(U2_fft[:n_fft//2])
U2_phase = np.angle(U2_fft[:n_fft//2])

plt.figure(figsize=(12, 8))
plt.subplot(2,1,1)
plt.plot(freq_pos, U2_mod, linewidth=1.5)
plt.xlabel('Частота, Гц')
plt.ylabel('|S(f)|')
plt.title('Модуль спектральной плотности (сигнал 2)')
plt.grid(True)
plt.xlim(0, 20)

plt.subplot(2,1,2)
plt.plot(freq_pos, U2_phase, linewidth=1.5)
plt.xlabel('Частота, Гц')
plt.ylabel('arg(S(f)), рад')
plt.title('Аргумент спектральной плотности (сигнал 2)')
plt.grid(True)
plt.xlim(0, 20)
plt.tight_layout()
plt.savefig('fig3.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Оптимальный шаг дискретизации и дискретизированный сигнал
# Определение верхней граничной частоты по уровню 0.05 от максимума
max_amp1 = np.max(U1_mod)
f_cut_idx1 = np.where(U1_mod > 0.05 * max_amp1)[0]
f_max1 = freq_pos[f_cut_idx1[-1]] if len(f_cut_idx1) > 0 else 10
fd1 = 2 * f_max1
Ts1 = 1 / fd1

max_amp2 = np.max(U2_mod)
f_cut_idx2 = np.where(U2_mod > 0.05 * max_amp2)[0]
f_max2 = freq_pos[f_cut_idx2[-1]] if len(f_cut_idx2) > 0 else 8
fd2 = 2 * f_max2
Ts2 = 1 / fd2

print(f"Сигнал 1: f_max = {f_max1:.2f} Гц, f_d = {fd1:.2f} Гц, T_s = {Ts1:.4f} с")
print(f"Сигнал 2: f_max = {f_max2:.2f} Гц, f_d = {fd2:.2f} Гц, T_s = {Ts2:.4f} с")

# Дискретизация
t_samples1 = np.arange(0, T_total + Ts1, Ts1)
u_samples1 = create_signal(t1, u1, t_samples1)

t_samples2 = np.arange(0, T_total + Ts2, Ts2)
u_samples2 = create_signal(t2, u2, t_samples2)

plt.figure(figsize=(12, 5))
plt.subplot(1,2,1)
plt.plot(t_analog, u1_analog, 'b-', alpha=0.5, label='Аналоговый')
plt.stem(t_samples1, u_samples1, linefmt='r-', markerfmt='ro', basefmt='k-', label='Дискретизированный')
plt.xlabel('Время, с')
plt.ylabel('Амплитуда')
plt.title(f'Сигнал 1, T_s = {Ts1:.3f} с')
plt.grid(True)
plt.legend()

plt.subplot(1,2,2)
plt.plot(t_analog, u2_analog, 'b-', alpha=0.5, label='Аналоговый')
plt.stem(t_samples2, u_samples2, linefmt='r-', markerfmt='ro', basefmt='k-', label='Дискретизированный')
plt.xlabel('Время, с')
plt.ylabel('Амплитуда')
plt.title(f'Сигнал 2, T_s = {Ts2:.3f} с')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig('fig4.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Восстановление по Котельникову
def kotelnikov_reconstruction(samples, t_sample_points, t_reconstruct):
    """Восстановление сигнала по отсчётам через sinc-интерполяцию"""
    reconstructed = np.zeros_like(t_reconstruct)
    Ts = t_sample_points[1] - t_sample_points[0]
    for n, tn in enumerate(t_sample_points):
        reconstructed += samples[n] * np.sinc((t_reconstruct - tn) / Ts)
    return reconstructed

t_recon = np.linspace(0, T_total, 1000)
recon1 = kotelnikov_reconstruction(u_samples1, t_samples1, t_recon)
recon2 = kotelnikov_reconstruction(u_samples2, t_samples2, t_recon)

plt.figure(figsize=(12, 10))

plt.subplot(2,1,1)
plt.plot(t_analog, u1_analog, 'b-', label='Исходный', linewidth=1.5, alpha=0.7)
plt.plot(t_recon, recon1, 'r--', label='Восстановленный', linewidth=1.5)
plt.xlabel('Время, с')
plt.ylabel('Амплитуда')
plt.title('Сигнал 1: восстановление по Котельникову')
plt.grid(True)
plt.legend()

plt.subplot(2,1,2)
plt.plot(t_analog, u2_analog, 'b-', label='Исходный', linewidth=1.5, alpha=0.7)
plt.plot(t_recon, recon2, 'r--', label='Восстановленный', linewidth=1.5)
plt.xlabel('Время, с')
plt.ylabel('Амплитуда')
plt.title('Сигнал 2: восстановление по Котельникову')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig('fig5.png', dpi=300, bbox_inches='tight')
plt.close()

print("Все графики сохранены.")