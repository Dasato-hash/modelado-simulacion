import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
import seaborn as sns
import random
import pandas as pd

# Configurar estilo de seaborn para gráficas más bonitas
sns.set_style("whitegrid")
sns.set_palette("husl")

class VehiculoAutonomoRL:
    def __init__(self, tamaño_rejilla=12):
        self.tamaño_rejilla = tamaño_rejilla
        
        # Configuración del entorno
        self.inicio = [0, 0]
        self.destino = [tamaño_rejilla-1, tamaño_rejilla-1]
        
        # Crear entorno urbano realista
        self.obstaculos = self.crear_entorno_urbano()
        
        # Zonas especiales
        self.zonas_trafico = [[3, 3], [7, 7], [10, 5]]
        self.zonas_parqueo = [[2, 8], [8, 2]]
        
        # Parámetros de Q-learning
        self.tasa_aprendizaje = 0.15  # Tasa de aprendizaje
        self.factor_descuento = 0.95  # Factor de descuento
        self.tasa_exploracion = 0.3  # Tasa de exploración inicial
        self.decaimiento_exploracion = 0.998
        self.exploracion_minima = 0.01
        
        # Acciones posibles (5 acciones)
        self.num_acciones = 5  # 0:↑, 1:↓, 2:←, 3:→, 4:⏸️
        self.nombres_acciones = ['Arriba', 'Abajo', 'Izquierda', 'Derecha', 'Esperar']
        
        # Inicializar tabla-Q
        self.tabla_Q = self.inicializar_tabla_Q()
        
        # Estadísticas de entrenamiento
        self.historial_entrenamiento = []
        self.recompensas_episodio = []
        self.longitudes_episodio = []
        
        print(f"🚗 Sistema Autónomo RL Inicializado")
        print(f"   Tamaño del entorno: {tamaño_rejilla}x{tamaño_rejilla}")
        print(f"   Estados posibles: {len(self.tabla_Q)}")
        print(f"   Acciones disponibles: {self.num_acciones}")

    def crear_entorno_urbano(self):
        """Crea un entorno urbano con obstáculos realistas"""
        obstaculos = []
        
        # Edificios (estructuras grandes)
        edificios = [
            [[2, 2], [2, 3], [2, 4], [3, 2], [3, 3], [3, 4], [4, 2], [4, 3]],
            [[7, 7], [7, 8], [7, 9], [8, 7], [8, 8], [8, 9], [9, 7], [9, 8]],
            [[5, 10], [5, 11], [6, 10], [6, 11], [7, 10], [7, 11]]
        ]
        
        for edificio in edificios:
            obstaculos.extend(edificio)
        
        # Pequeños obstáculos (árboles, postes)
        for _ in range(15):
            x, y = random.randint(0, self.tamaño_rejilla-1), random.randint(0, self.tamaño_rejilla-1)
            if [x, y] not in [self.inicio, self.destino]:
                obstaculos.append([x, y])
        
        return obstaculos

    def inicializar_tabla_Q(self):
        """Inicializa la tabla Q con valores aleatorios pequeños"""
        tabla_Q = {}
        for i in range(self.tamaño_rejilla):
            for j in range(self.tamaño_rejilla):
                estado = [i, j]
                if not self.es_obstaculo(estado):
                    # Pequeños valores aleatorios para promover exploración inicial
                    tabla_Q[f"{i},{j}"] = np.random.uniform(-0.1, 0.1, size=self.num_acciones)
        return tabla_Q

    def es_obstaculo(self, posicion):
        """Verifica si una posición es un obstáculo"""
        return posicion in self.obstaculos

    def es_estado_valido(self, estado):
        """Verifica si un estado es válido"""
        x, y = estado
        return (0 <= x < self.tamaño_rejilla and 
                0 <= y < self.tamaño_rejilla and 
                not self.es_obstaculo(estado))

    def ejecutar_paso(self, estado, accion):
        """Ejecuta una acción en el entorno"""
        x, y = estado
        
        # Aplicar acción
        if accion == 0: x -= 1  # Arriba
        elif accion == 1: x += 1  # Abajo
        elif accion == 2: y -= 1  # Izquierda
        elif accion == 3: y += 1  # Derecha
        # Acción 4: Esperar (no se mueve)
        
        siguiente_estado = [x, y]
        
        # Verificar validez del movimiento
        if not self.es_estado_valido(siguiente_estado):
            return estado, -20, False  # Penalización por chocar
        
        # Calcular recompensa
        recompensa = self.calcular_recompensa(estado, siguiente_estado, accion)
        
        # Verificar si llegó al destino
        terminado = (siguiente_estado == self.destino)
        
        return siguiente_estado, recompensa, terminado

    def calcular_recompensa(self, estado_actual, siguiente_estado, accion):
        """Calcula la recompensa para una transición"""
        recompensa = 0
        
        # Costo base por movimiento (o por esperar)
        if accion == 4:  # Esperar
            recompensa -= 0.5
        else:  # Moverse
            recompensa -= 0.1
        
        # Premio por acercarse al objetivo
        distancia_actual = abs(estado_actual[0] - self.destino[0]) + abs(estado_actual[1] - self.destino[1])
        distancia_siguiente = abs(siguiente_estado[0] - self.destino[0]) + abs(siguiente_estado[1] - self.destino[1])
        
        if distancia_siguiente < distancia_actual:
            recompensa += 2  # Premio por acercarse
        elif distancia_siguiente > distancia_actual:
            recompensa -= 1  # Penalización por alejarse
        
        # Zonas especiales
        if siguiente_estado in self.zonas_trafico:
            recompensa -= 3  # Penalización por zona de tráfico
        
        if siguiente_estado in self.zonas_parqueo:
            recompensa += 1  # Pequeño premio por zona de parking
        
        # Gran premio por llegar al destino
        if siguiente_estado == self.destino:
            recompensa += 100
        
        return recompensa

    def elegir_accion(self, estado, episodio=None, episodios_totales=None):
        """Política ε-greedy con decaimiento adaptativo"""
        clave_estado = f"{estado[0]},{estado[1]}"
        
        # ε-greedy
        if random.random() < self.tasa_exploracion:
            return random.randint(0, self.num_acciones - 1)
        else:
            if clave_estado in self.tabla_Q:
                return np.argmax(self.tabla_Q[clave_estado])
            return random.randint(0, self.num_acciones - 1)

    def entrenar(self, episodios=800, mostrar_progreso=True):
        """Entrena el agente usando Q-learning"""
        print("\n" + "="*50)
        print("🚀 FASE 1: ENTRENAMIENTO DEL AGENTE RL")
        print("="*50)
        
        for episodio in range(episodios):
            estado = self.inicio.copy()
            terminado = False
            recompensa_total = 0
            pasos = 0
            
            while not terminado and pasos < 200:  # Límite de pasos por episodio
                accion = self.elegir_accion(estado, episodio, episodios)
                siguiente_estado, recompensa, terminado = self.ejecutar_paso(estado, accion)
                
                # Aprender (actualizar tabla-Q)
                self.actualizar_valor_Q(estado, accion, recompensa, siguiente_estado)
                
                estado = siguiente_estado
                recompensa_total += recompensa
                pasos += 1
            
            # Guardar estadísticas
            self.recompensas_episodio.append(recompensa_total)
            self.longitudes_episodio.append(pasos)
            
            # Decaimiento de epsilon
            self.tasa_exploracion = max(self.exploracion_minima, self.tasa_exploracion * self.decaimiento_exploracion)
            
            # Mostrar progreso cada 100 episodios
            if mostrar_progreso and episodio % 100 == 0:
                recompensa_promedio = np.mean(self.recompensas_episodio[-100:]) if len(self.recompensas_episodio) >= 100 else recompensa_total
                print(f"   Episodio {episodio:4d} | Recompensa: {recompensa_total:7.2f} | "
                      f"Pasos: {pasos:3d} | ε: {self.tasa_exploracion:.3f} | "
                      f"Prom(100): {recompensa_promedio:7.2f}")
        
        print("✅ Entrenamiento completado!")
        print(f"   Total episodios: {episodios}")
        print(f"   Recompensa promedio final: {np.mean(self.recompensas_episodio[-100:]):.2f}")

    def actualizar_valor_Q(self, estado, accion, recompensa, siguiente_estado):
        """Actualiza el valor Q usando la ecuación de Q-learning"""
        clave_estado = f"{estado[0]},{estado[1]}"
        clave_siguiente = f"{siguiente_estado[0]},{siguiente_estado[1]}"
        
        if clave_estado in self.tabla_Q and clave_siguiente in self.tabla_Q:
            Q_actual = self.tabla_Q[clave_estado][accion]
            Q_siguiente_max = np.max(self.tabla_Q[clave_siguiente])
            
            # Fórmula de Q-learning
            nuevo_Q = Q_actual + self.tasa_aprendizaje * (recompensa + self.factor_descuento * Q_siguiente_max - Q_actual)
            self.tabla_Q[clave_estado][accion] = nuevo_Q

    def visualizar_progreso_entrenamiento(self):
        """Visualiza el progreso del entrenamiento con gráficas detalladas"""
        print("\n" + "="*50)
        print("📊 FASE 2: ANÁLISIS DEL APRENDIZAJE")
        print("="*50)
        
        # Crear DataFrame para análisis
        datos = pd.DataFrame({
            'Episodio': range(len(self.recompensas_episodio)),
            'Recompensa': self.recompensas_episodio,
            'Pasos': self.longitudes_episodio
        })
        
        # Calcular medias móviles
        ventana = 50
        datos['Recompensa_MA'] = datos['Recompensa'].rolling(window=ventana).mean()
        datos['Pasos_MA'] = datos['Pasos'].rolling(window=ventana).mean()
        
        # Crear figura con 4 subplots
        fig, ejes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Progreso del Entrenamiento - Q-learning', fontsize=16, fontweight='bold')
        
        # 1. Recompensa por episodio
        ejes[0, 0].plot(datos['Episodio'], datos['Recompensa'], alpha=0.6, linewidth=0.8, label='Recompensa')
        ejes[0, 0].plot(datos['Episodio'], datos['Recompensa_MA'], 'r-', linewidth=2, label=f'Media Móvil ({ventana} eps)')
        ejes[0, 0].set_xlabel('Episodio')
        ejes[0, 0].set_ylabel('Recompensa')
        ejes[0, 0].set_title('Recompensa por Episodio')
        ejes[0, 0].legend()
        ejes[0, 0].grid(True, alpha=0.3)
        
        # 2. Distribución de recompensas (histograma)
        ejes[0, 1].hist(datos['Recompensa'], bins=30, edgecolor='black', alpha=0.7)
        ejes[0, 1].axvline(x=np.mean(datos['Recompensa']), color='r', linestyle='--', 
                          label=f'Media: {np.mean(datos["Recompensa"]):.2f}')
        ejes[0, 1].set_xlabel('Recompensa')
        ejes[0, 1].set_ylabel('Frecuencia')
        ejes[0, 1].set_title('Distribución de Recompensas')
        ejes[0, 1].legend()
        ejes[0, 1].grid(True, alpha=0.3)
        
        # 3. Longitud de episodios
        ejes[1, 0].plot(datos['Episodio'], datos['Pasos'], alpha=0.6, linewidth=0.8, color='green', label='Pasos')
        ejes[1, 0].plot(datos['Episodio'], datos['Pasos_MA'], 'b-', linewidth=2, label=f'Media Móvil ({ventana} eps)')
        ejes[1, 0].set_xlabel('Episodio')
        ejes[1, 0].set_ylabel('Pasos por Episodio')
        ejes[1, 0].set_title('Evolución de la Eficiencia')
        ejes[1, 0].legend()
        ejes[1, 0].grid(True, alpha=0.3)
        
        # 4. Mapa de calor de valores Q máximos
        mapa_calor_Q = np.zeros((self.tamaño_rejilla, self.tamaño_rejilla))
        for i in range(self.tamaño_rejilla):
            for j in range(self.tamaño_rejilla):
                clave = f"{i},{j}"
                if clave in self.tabla_Q:
                    mapa_calor_Q[i, j] = np.max(self.tabla_Q[clave])
        
        im = ejes[1, 1].imshow(mapa_calor_Q, cmap='viridis', aspect='auto')
        ejes[1, 1].set_title('Mapa de Calor - Valores Q Máximos')
        ejes[1, 1].set_xlabel('Coordenada X')
        ejes[1, 1].set_ylabel('Coordenada Y')
        plt.colorbar(im, ax=ejes[1, 1])
        
        # Añadir obstáculos al heatmap
        for obs in self.obstaculos:
            ejes[1, 1].add_patch(patches.Rectangle((obs[1]-0.5, obs[0]-0.5), 1, 1, 
                                                   fill=False, edgecolor='red', linewidth=1))
        
        plt.tight_layout()
        plt.show()
        
        # Gráfica adicional: Valor Q por acción
        self.graficar_valores_accion()

    def graficar_valores_accion(self):
        """Visualiza los valores Q por acción para algunos estados clave"""
        fig, ejes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Estados a analizar
        estados_analizar = [
            (self.inicio[0], self.inicio[1], "Estado Inicial"),
            (5, 5, "Estado Intermedio"),
            (self.destino[0]-1, self.destino[1]-1, "Cerca del Destino")
        ]
        
        for idx, (x, y, titulo) in enumerate(estados_analizar):
            clave = f"{x},{y}"
            if clave in self.tabla_Q:
                ejes[idx].bar(range(self.num_acciones), self.tabla_Q[clave])
                ejes[idx].set_xlabel('Acción')
                ejes[idx].set_ylabel('Valor Q')
                ejes[idx].set_title(titulo)
                ejes[idx].set_xticks(range(self.num_acciones))
                ejes[idx].set_xticklabels(self.nombres_acciones, rotation=45)
                ejes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

    def encontrar_ruta_optima(self):
        """Encuentra la ruta óptima usando la política aprendida"""
        print("\n" + "="*50)
        print("🗺️  FASE 3: BUSCANDO RUTA ÓPTIMA")
        print("="*50)
        
        estado = self.inicio.copy()
        ruta = [estado.copy()]
        acciones_tomadas = []
        recompensa_total = 0
        pasos = 0
        
        while pasos < 100:  # Límite de seguridad
            clave_estado = f"{estado[0]},{estado[1]}"
            
            if clave_estado in self.tabla_Q:
                accion = np.argmax(self.tabla_Q[clave_estado])
            else:
                print(f"⚠️  Estado desconocido: {estado}")
                break
            
            siguiente_estado, recompensa, terminado = self.ejecutar_paso(estado, accion)
            
            ruta.append(siguiente_estado.copy())
            acciones_tomadas.append(accion)
            recompensa_total += recompensa
            pasos += 1
            
            if terminado or siguiente_estado == self.destino:
                print(f"🎯 ¡Destino alcanzado en {pasos} pasos!")
                print(f"   Recompensa total: {recompensa_total:.2f}")
                break
            
            estado = siguiente_estado
        
        # Análisis de la ruta
        estados_unicos = len(set([f"{p[0]},{p[1]}" for p in ruta]))
        eficiencia = (pasos / (self.tamaño_rejilla * 2)) * 100
        
        print(f"\n📊 Estadísticas de la ruta:")
        print(f"   • Pasos totales: {pasos}")
        print(f"   • Estados únicos visitados: {estados_unicos}")
        print(f"   • Eficiencia: {eficiencia:.1f}%")
        print(f"   • Acciones tomadas: {[self.nombres_acciones[a] for a in acciones_tomadas[:10]]}...")
        
        return ruta, acciones_tomadas, recompensa_total

    def crear_visualizacion_entorno(self):
        """Crea una visualización estática del entorno"""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Fondo del grid
        for i in range(self.tamaño_rejilla):
            for j in range(self.tamaño_rejilla):
                color = '#f0f0f0' if (i + j) % 2 == 0 else '#ffffff'
                ax.add_patch(patches.Rectangle((j, i), 1, 1, 
                                              facecolor=color, 
                                              edgecolor='gray', 
                                              linewidth=0.5))
        
        # Obstáculos
        for obs in self.obstaculos:
            ax.add_patch(patches.Rectangle((obs[1], obs[0]), 1, 1,
                                          facecolor='#2c3e50',
                                          edgecolor='black',
                                          alpha=0.8))
        
        # Zonas especiales
        for zona in self.zonas_trafico:
            ax.add_patch(patches.Rectangle((zona[1], zona[0]), 1, 1,
                                          facecolor='#f39c12',
                                          edgecolor='black',
                                          alpha=0.4))
        
        for zona in self.zonas_parqueo:
            ax.add_patch(patches.Rectangle((zona[1], zona[0]), 1, 1,
                                          facecolor='#27ae60',
                                          edgecolor='black',
                                          alpha=0.4))
        
        # Punto de inicio
        ax.text(self.inicio[1] + 0.5, self.inicio[0] + 0.5, '🏁',
               ha='center', va='center', fontsize=30,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8))
        
        # Destino
        ax.text(self.destino[1] + 0.5, self.destino[0] + 0.5, '🎯',
               ha='center', va='center', fontsize=30,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.8))
        
        # Configuración de la gráfica
        ax.set_xlim(0, self.tamaño_rejilla)
        ax.set_ylim(0, self.tamaño_rejilla)
        ax.invert_yaxis()
        ax.set_aspect('equal')
        ax.set_title('Entorno de Simulación - Sistema Autónomo', fontsize=14, fontweight='bold')
        ax.set_xlabel('Coordenada X')
        ax.set_ylabel('Coordenada Y')
        
        # Leyenda
        elementos_leyenda = [
            patches.Patch(facecolor='#2c3e50', alpha=0.8, label='Obstáculos'),
            patches.Patch(facecolor='#f39c12', alpha=0.4, label='Zona de Tráfico'),
            patches.Patch(facecolor='#27ae60', alpha=0.4, label='Zona de Parking'),
            patches.Patch(facecolor='lightgreen', alpha=0.8, label='Punto de Inicio'),
            patches.Patch(facecolor='lightcoral', alpha=0.8, label='Destino')
        ]
        ax.legend(handles=elementos_leyenda, loc='upper right', fontsize=10)
        
        plt.tight_layout()
        return fig, ax

    def animar_solucion(self, ruta, acciones_tomadas):
        """Crea una animación de la ruta encontrada"""
        print("\n" + "="*50)
        print("🎬 FASE 4: ANIMACIÓN DE LA SOLUCIÓN")
        print("="*50)
        
        fig, ax = self.crear_visualizacion_entorno()
        titulo = ax.set_title('Sistema Autónomo RL - Navegando hacia el destino', fontsize=14, fontweight='bold')
        
        # Preparar datos para la animación
        ruta_x = [p[1] + 0.5 for p in ruta]
        ruta_y = [p[0] + 0.5 for p in ruta]
        
        # Elementos de la animación
        texto_vehiculo = ax.text(ruta_x[0], ruta_y[0], '🚗', 
                              ha='center', va='center', fontsize=28)
        linea_ruta, = ax.plot([], [], 'b-', linewidth=3, alpha=0.6, label='Ruta tomada')
        puntos_visitados = ax.scatter([], [], c='blue', s=50, alpha=0.3, label='Estados visitados')
        
        texto_info = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                           verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        def inicializar():
            linea_ruta.set_data([], [])
            puntos_visitados.set_offsets(np.empty((0, 2)))
            texto_vehiculo.set_position((ruta_x[0], ruta_y[0]))
            texto_info.set_text(f'Paso: 0/{len(ruta)-1}\nPosición: {ruta[0]}\nAcción: Inicio')
            return linea_ruta, puntos_visitados, texto_vehiculo, texto_info
        
        def actualizar(frame):
            # Actualizar ruta
            linea_ruta.set_data(ruta_x[:frame+1], ruta_y[:frame+1])
            
            # Actualizar puntos visitados
            if frame > 0:
                visitados = np.array([[ruta_x[i], ruta_y[i]] for i in range(frame)])
                puntos_visitados.set_offsets(visitados)
            
            # Actualizar vehículo
            texto_vehiculo.set_position((ruta_x[frame], ruta_y[frame]))
            
            # Actualizar información
            if frame < len(acciones_tomadas):
                nombre_accion = self.nombres_acciones[acciones_tomadas[frame]]
            else:
                nombre_accion = "Llegada"
            
            texto_info.set_text(f'Paso: {frame}/{len(ruta)-1}\n'
                             f'Posición: {ruta[frame]}\n'
                             f'Acción: {nombre_accion}\n'
                             f'Distancia al destino: {abs(ruta[frame][0]-self.destino[0]) + abs(ruta[frame][1]-self.destino[1])}')
            
            # Cambiar color del título cuando llegue
            if ruta[frame] == self.destino:
                titulo.set_color('green')
                titulo.set_text('✅ ¡Destino Alcanzado!')
            
            return linea_ruta, puntos_visitados, texto_vehiculo, texto_info, titulo
        
        # Crear animación
        animacion = FuncAnimation(fig, actualizar, frames=len(ruta),
                            init_func=inicializar, interval=400, blit=False, repeat=False)
        
        # Guardar animación como GIF
        try:
            print("💾 Guardando animación como GIF...")
            animacion.save('solucion_vehiculo_autonomo.gif', 
                     writer=PillowWriter(fps=3),
                     dpi=100)
            print("✅ Animación guardada como 'solucion_vehiculo_autonomo.gif'")
        except Exception as e:
            print(f"⚠️  No se pudo guardar la animación: {e}")
            print("📺 Mostrando animación en pantalla...")
        
        # Mostrar animación
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.show()
        
        return animacion


# -------------------------
# DEMOSTRACIÓN COMPLETA
# -------------------------
if __name__ == "__main__":
    print("="*60)
    print("🤖 DEMOSTRACIÓN: APRENDIZAJE POR REFUERZO PARA SISTEMAS AUTÓNOMOS")
    print("="*60)
    print("Simulación de navegación autónoma usando Q-learning")
    print()
    
    # 1. Inicializar sistema
    print("🔧 Inicializando sistema autónomo...")
    sistema_av = VehiculoAutonomoRL(tamaño_rejilla=12)
    
    # Mostrar entorno inicial
    fig, ax = sistema_av.crear_visualizacion_entorno()
    plt.show()
    
    # 2. Entrenar el agente
    sistema_av.entrenar(episodios=600, mostrar_progreso=True)
    
    # 3. Visualizar progreso del entrenamiento
    sistema_av.visualizar_progreso_entrenamiento()
    
    # 4. Encontrar y mostrar ruta óptima
    ruta_optima, acciones_tomadas, recompensa_total = sistema_av.encontrar_ruta_optima()
    
    # 5. Crear animación de la solución
    animacion = sistema_av.animar_solucion(ruta_optima, acciones_tomadas)
    
    # 6. Resumen final
    print("\n" + "="*60)
    print("📋 RESUMEN FINAL DE LA DEMOSTRACIÓN")
    print("="*60)
    print("✅ Sistema autónomo entrenado exitosamente")
    print("✅ Ruta óptima encontrada y visualizada")
    print("✅ Animación generada y guardada")
    print()
    print("🎯 Puntos clave demostrados:")
    print("   1. Aprendizaje por refuerzo (Q-learning)")
    print("   2. Exploración vs Explotación (ε-greedy)")
    print("   3. Función de recompensa diseñada")
    print("   4. Convergencia del algoritmo")
    print("   5. Toma de decisiones en tiempo real")
    print()
    print("🚀 ¡Demostración completada exitosamente!")