import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from typing import List, Tuple, Dict

# --- КОНФИГУРАЦИЯ ---
DT = 20  # дискретность в секундах
DURATION_DAYS = 7
TOTAL_POINTS = int((DURATION_DAYS * 24 * 3600) / DT)
# Используем 's' (строчная) для секунд, это стандартный алиас в pandas
TIME_STAMPS = pd.date_range(start='2023-01-01', periods=TOTAL_POINTS, freq=f'{DT}s')

# Параметры генерации дрейфов
NUM_DRIFTS_MIN = 3
NUM_DRIFTS_MAX = 5

# Параметры алгоритмов
WINDOW_SIZE = 50  # размер скользящего окна для анализа
HYSTERESIS_THRESHOLD = 0.15  # коэффициент гистерезиса (15% от порога срабатывания)

# Состояния автомата
STATE_SEARCH = 0
STATE_MONITOR = 1
STATE_DRIFT = 2

STATE_NAMES = {
    STATE_SEARCH: "Поиск базы",
    STATE_MONITOR: "Мониторинг",
    STATE_DRIFT: "ДРЕЙФ"
}

# Цвета для состояний
STATE_COLORS = {
    STATE_SEARCH: 'rgba(100, 200, 100, 0.3)',   # Зеленый полупрозрачный
    STATE_MONITOR: 'rgba(200, 200, 100, 0.3)',  # Желтый полупрозрачный
    STATE_DRIFT: 'rgba(200, 100, 100, 0.5)'     # Красный полупрозрачный
}

def generate_base_signal(length: int, base_level: float, noise_std: float) -> np.ndarray:
    """Генерация базового сигнала с шумом"""
    return base_level + np.random.normal(0, noise_std, length)

def add_drift_step(signal: np.ndarray, start_idx: int, duration: int, magnitude: float) -> np.ndarray:
    """Добавление ступенчатого дрейфа"""
    drift = np.zeros_like(signal)
    drift[start_idx:start_idx+duration] = magnitude
    # Накопительный эффект для ступеньки (сдвиг уровня)
    signal_out = signal.copy()
    signal_out[start_idx:] += magnitude
    return signal_out

def add_drift_slope(signal: np.ndarray, start_idx: int, duration: int, magnitude: float) -> np.ndarray:
    """Добавление плавного линейного дрейфа"""
    signal_out = signal.copy()
    slope = np.linspace(0, magnitude, duration)
    end_idx = min(start_idx + duration, len(signal))
    actual_duration = end_idx - start_idx
    signal_out[start_idx:end_idx] += np.linspace(0, magnitude, actual_duration)
    # После дрейфа уровень остается повышенным (или можно сбросить, зависит от физики, тут оставим сдвиг)
    if end_idx < len(signal):
        signal_out[end_idx:] += magnitude
    return signal_out

def generate_dataset_with_drifts() -> Tuple[np.ndarray, List[Dict]]:
    """Генерация набора данных №1 с случайными дрейфами"""
    np.random.seed()  # Случайное зерно
    base_level = np.random.uniform(10, 20)
    noise_std = np.random.uniform(0.1, 0.3)
    
    data = generate_base_signal(TOTAL_POINTS, base_level, noise_std)
    drifts_info = []
    
    num_drifts = np.random.randint(NUM_DRIFTS_MIN, NUM_DRIFTS_MAX + 1)
    
    # Генерируем случайные позиции для дрейфов, чтобы они не накладывались
    possible_starts = np.linspace(int(TOTAL_POINTS * 0.1), int(TOTAL_POINTS * 0.9), num_drifts + 2).astype(int)
    possible_starts = possible_starts[1:-1] # Убираем края
    
    current_shift = 0
    
    for i, start_idx in enumerate(possible_starts):
        duration = np.random.randint(50, 300) # Длительность дрейфа в точках
        is_step = np.random.rand() > 0.5
        magnitude = np.random.uniform(2, 5) * (1 if np.random.rand() > 0.5 else -1)
        
        drift_type = "step" if is_step else "slope"
        
        if is_step:
            data = add_drift_step(data, start_idx, duration, magnitude)
        else:
            data = add_drift_slope(data, start_idx, duration, magnitude)
            
        drifts_info.append({
            'start': start_idx,
            'end': start_idx + duration,
            'type': drift_type,
            'magnitude': magnitude
        })
        
    return data, drifts_info

def generate_noise_dataset() -> np.ndarray:
    """Генерация набора данных №2 (чистый шум/колебания)"""
    np.random.seed()
    base_level = np.random.uniform(10, 20)
    # Шум большой, чтобы имитировать нестабильность
    noise_std = np.random.uniform(1.0, 2.0) 
    return generate_base_signal(TOTAL_POINTS, base_level, noise_std)

# --- АЛГОРИТМЫ ---

class DriftDetector:
    def __init__(self, method: str):
        self.method = method
        self.state = STATE_SEARCH
        self.base_mean = None
        self.base_std = None
        self.points_in_state = 0
        self.history_criteria = []
        self.states_history = []
        
        # Пороги (будут настроены в зависимости от метода)
        self.threshold_stability = None
        self.threshold_drift = None
        
    def reset(self):
        self.state = STATE_SEARCH
        self.base_mean = None
        self.base_std = None
        self.points_in_state = 0
        self.history_criteria = []
        self.states_history = []

    def calculate_criteria(self, window: np.ndarray) -> float:
        """Расчет критерия в зависимости от метода"""
        if self.method == 'variance_mean':
            # Критерий: комбинация отклонения среднего и изменения дисперсии
            if self.base_mean is None:
                return 0.0
            mean_diff = abs(np.mean(window) - self.base_mean)
            # Нормализуем разницу среднего на базовое стандартное отклонение
            score = mean_diff / (self.base_std + 1e-6)
            return score
            
        elif self.method == 'cusum':
            # CUSUM (Cumulative Sum Control Chart)
            if self.base_mean is None:
                return 0.0
            target = self.base_mean
            # Допустимое отклонение (slack parameter) k обычно половина ожидаемого сдвига
            k = 0.5 * (self.threshold_drift if self.threshold_drift else 1.0)
            cusum_pos = 0
            cusum_neg = 0
            
            # Считаем CUSUM только по текущему окну относительно базы
            # Упрощенная версия для онлайн окна: сумма отклонений
            diff = window - target
            cusum_val = np.sum(np.abs(diff)) / len(window)
            return cusum_val / (self.base_std + 1e-6)
            
        elif self.method == 'mann_kendall':
            # Тренд внутри окна (наклон)
            # Для скорости считаем просто линейный регрессионный коэффициент (slope)
            if self.base_std is None or len(window) < 5:
                return 0.0
            x = np.arange(len(window))
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, window)
            # Нормализуем наклон относительно шума
            return abs(slope) * len(window) / (self.base_std + 1e-6)
            
        return 0.0

    def process_point(self, value: float, window: np.ndarray) -> int:
        """Обработка одной точки. Возвращает текущее состояние."""
        
        # Расчет критерия
        criterion = self.calculate_criteria(window)
        self.history_criteria.append(criterion)
        
        # Логика конечного автомата
        if self.state == STATE_SEARCH:
            # Ищем стабильность: низкая дисперсия в окне
            current_std = np.std(window)
            current_mean = np.mean(window)
            
            # Если дисперсия низкая и мы набрали достаточное окно
            # Для упрощения считаем, что если мы в поиске, мы просто ждем накопления статистики
            self.points_in_state += 1
            
            if self.points_in_state > WINDOW_SIZE:
                # База найдена
                self.base_mean = current_mean
                self.base_std = current_std if current_std > 0.01 else 0.01
                
                # Установка порогов динамически
                # Порог срабатывания дрейфа: 3 сигмы от базы
                self.threshold_drift = 3.0 
                # Порог возврата (гистерезис): 1.5 сигмы (или меньше, чтобы не дребезжало)
                self.threshold_stability = 1.5
                
                self.state = STATE_MONITOR
                self.points_in_state = 0
                
        elif self.state == STATE_MONITOR:
            self.points_in_state += 1
            
            # Проверка на дрейф
            if criterion > self.threshold_drift:
                self.state = STATE_DRIFT
                self.points_in_state = 0
                # Сброс базы, так как старый уровень не актуален
                self.base_mean = None
                self.base_std = None
                
        elif self.state == STATE_DRIFT:
            self.points_in_state += 1
            
            # В состоянии дрейфа мы ждем, пока сигнал не стабилизируется на НОВОМ уровне
            # Или пока критерий не упадет ниже порога с учетом гистерезиса?
            # По ТЗ: "после окончания дрейфа опять ищется стабильность".
            # Значит, мы должны обнаружить, что движение прекратилось и установился новый уровень.
            
            # Проверяем дисперсию в текущем окне (она должна быть низкой, если дрейф закончился)
            current_std = np.std(window)
            
            # Если критерий упал (тренд исчез) и дисперсия низкая
            # Для простоты: если критерий стал меньше порога стабильности (с гистерезисом)
            if criterion < self.threshold_stability:
                # Проверяем, стабильно ли это какое-то время
                if self.points_in_state > WINDOW_SIZE // 2:
                    # Фиксируем новую базу
                    self.base_mean = np.mean(window)
                    self.base_std = current_std if current_std > 0.01 else 0.01
                    self.state = STATE_MONITOR
                    self.points_in_state = 0

        self.states_history.append(self.state)
        return self.state

def run_detector(data: np.ndarray, method: str) -> Tuple[List[int], List[float]]:
    detector = DriftDetector(method)
    states = []
    
    # Скользящее окно
    window = []
    
    for i, val in enumerate(data):
        window.append(val)
        if len(window) > WINDOW_SIZE:
            window.pop(0)
        
        if len(window) == WINDOW_SIZE:
            state = detector.process_point(val, np.array(window))
        else:
            state = STATE_SEARCH # Заполнение окна
            detector.states_history.append(state)
            detector.history_criteria.append(0.0)
            
    return detector.states_history, detector.history_criteria

def plot_results(data: np.ndarray, states: List[int], criteria: List[float], method_name: str, suffix: str):
    # Создаем 3 подграфика:
    # 1. Сигнал
    # 2. Карта состояний (цветная полоса)
    # 3. Критерий
    fig = make_subplots(
        rows=3, cols=1, 
        shared_xaxes=True, 
        vertical_spacing=0.03, 
        row_heights=[0.5, 0.15, 0.35],
        subplot_titles=(
            f'Сигнал ({method_name})', 
            'Статус алгоритма', 
            'Критерий'
        )
    )

    # --- 1. ГРАФИК СИГНАЛА ---
    fig.add_trace(
        go.Scatter(
            x=TIME_STAMPS, 
            y=data, 
            mode='lines', 
            name='Сигнал', 
            line=dict(color='black', width=1),
            hoverinfo='x+y+name'
        ), 
        row=1, col=1
    )

    # --- 2. КАРТА СОСТОЯНИЙ (Цветная полоса) ---
    # Преобразуем состояния в числовые значения для heatmap
    # STATE_SEARCH=0, STATE_MONITOR=1, STATE_DRIFT=2
    # Но лучше сделать это через scatter с маркерами или bar, чтобы было четко видно переключения
    
    # Создадим массив для цветовой полосы
    # Используем go.Scatter с fill='tozeroy' или просто большие маркеры
    # Самый надежный способ для временных рядов состояний - go.Bar или go.Scatter step
    
    state_numeric = np.array(states)
    
    # Добавим следящую линию состояний
    fig.add_trace(
        go.Scatter(
            x=TIME_STAMPS,
            y=state_numeric + 1, # Сдвиг на 1, чтобы 0 был виден (y=1, 2, 3)
            mode='lines',
            line=dict(shape='hv', color='blue', width=2),
            name='Состояние',
            hovertext=[STATE_NAMES[s] for s in states],
            hoverinfo='x+text',
            showlegend=False
        ),
        row=2, col=1
    )
    
    # Закрасим фон второго графика цветами состояний
    # Для этого добавим прямоугольники на второй сабплот
    state_segments = []
    if len(states) > 0:
        current_state = states[0]
        start_idx = 0
        
        for i in range(1, len(states)):
            if states[i] != current_state:
                state_segments.append((start_idx, i, current_state))
                current_state = states[i]
                start_idx = i
        state_segments.append((start_idx, len(states), current_state))

    y_min_2, y_max_2 = 0.5, 3.5 # Границы по Y для второго графика
    
    for start, end, state in state_segments:
        color = STATE_COLORS.get(state, 'gray')
        # Корректируем индексы
        x0_idx = min(start, len(TIME_STAMPS) - 1)
        x1_idx = min(end, len(TIME_STAMPS) - 1)
        
        # Прямоугольник на втором графике (полоса состояний)
        fig.add_shape(
            type="rect",
            x0=TIME_STAMPS[x0_idx],
            x1=TIME_STAMPS[x1_idx],
            y0=y_min_2,
            y1=y_max_2,
            fillcolor=color,
            line=dict(width=0),
            row=2, col=1,
            showlegend=False
        )
    
    # Настроим оси второго графика
    fig.update_yaxes(range=[y_min_2, y_max_2], tickvals=[1, 2, 3], ticktext=["Поиск", "Мониторинг", "ДРЕЙФ"], row=2, col=1)


    # --- 3. ГРАФИК КРИТЕРИЯ ---
    fig.add_trace(
        go.Scatter(
            x=TIME_STAMPS, 
            y=criteria, 
            mode='lines', 
            name='Критерий', 
            line=dict(color='blue', width=1),
            hoverinfo='x+y+name'
        ), 
        row=3, col=1
    )
    
    # Пороговые линии (статичные для визуализации, хотя в коде они динамические)
    # Мы не знаем точные значения в каждый момент, но обычно threshold_drift=3.0, stability=1.5
    fig.add_hline(
        y=3.0, line_dash="dash", line_color="red", 
        annotation_text="Порог дрейфа (~3σ)", 
        annotation_font_size=10,
        row=3, col=1
    )
    fig.add_hline(
        y=1.5, line_dash="dot", line_color="green", 
        annotation_text="Порог возврата (~1.5σ)", 
        annotation_font_size=10,
        row=3, col=1
    )

    # --- ОБЩИЕ НАСТРОЙКИ ---
    fig.update_layout(
        title=f"Анализ дрейфа: {method_name} ({suffix})",
        height=900,
        hovermode='x unified',
        # Легенда теперь компактная, только для сигнала и критерия
        legend=dict(
            orientation="h", 
            yanchor="bottom", 
            y=1.02, 
            xanchor="center", 
            x=0.5
        ),
        margin=dict(l=50, r=50, t=60, b=50)
    )
    
    # Форматирование дат на оси X (только на нижнем графике, остальные скрыты из-за shared_xaxes)
    fig.update_xaxes(
        tickformat="%Y-%m-%d<br>%H:%M", 
        tickangle=45,
        row=3, col=1
    )

    filename = f"drift_analysis_{method_name}_{suffix}.html"
    fig.write_html(filename)
    print(f"График сохранен: {filename}")

def main():
    print("Генерация данных...")
    # Набор 1: С дрейфами
    data_drifts, info = generate_dataset_with_drifts()
    print(f"Сгенерировано {len(info)} дрейфов.")
    for i, d in enumerate(info):
        print(f"  Дрейф {i+1}: {d['type']} с {d['start']} по {d['end']}, магнитуда {d['magnitude']:.2f}")

    # Набор 2: Чистый шум
    data_noise = generate_noise_dataset()
    print("Сгенерирован шумовой набор.")

    methods = ['variance_mean', 'cusum', 'mann_kendall']
    
    # Обработка набора с дрейфами
    print("\n--- Обработка набора с дрейфами ---")
    for method in methods:
        print(f"Запуск метода: {method}...")
        states, criteria = run_detector(data_drifts, method)
        plot_results(data_drifts, states, criteria, method, "with_drifts")

    # Обработка шумового набора
    print("\n--- Обработка шумового набора ---")
    for method in methods:
        print(f"Запуск метода: {method}...")
        states, criteria = run_detector(data_noise, method)
        plot_results(data_noise, states, criteria, method, "noise_only")

    print("\nГотово! Откройте полученные HTML файлы в браузере.")

if __name__ == "__main__":
    main()