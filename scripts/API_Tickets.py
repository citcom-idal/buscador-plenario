import requests
from datetime import datetime
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# Configuración de conexión
API_URL = 'https://cau.dipualba.es/api/nks-osticket.php'

# La API KEY está en .env (ignorado por git), nunca en el código!
load_dotenv(Path(__file__).resolve().parent.parent / '.env')
API_KEY = os.getenv('OSTICKET_API_KEY')

if not API_KEY:
    print(
        "[ERROR DE CONFIGURACIÓN] Falta la variable OSTICKET_API_KEY en el archivo .env",
        file=sys.stderr,
    )
    sys.exit(1)

headers = {
    'X-Api-Key': API_KEY,
    'Origin': 'https://cau.dipualba.es',
    'Accept': 'application/json'
}

def descargar_lista_tickets():
    """Descarga la lista de tickets (sin hilo) desde 2024 en adelante."""
    tickets_filtrados = []
    limit = 50
    offset = 0
    
    print("Iniciando descarga y filtrado de tickets (desde 2024 en adelante)...\n")
    
    while True:
        # Solicitamos la lista ordenada por fecha de creación (descendente por defecto)
        params = {
            'action': 'tickets.list',
            'limit': limit,
            'offset': offset,
            'sort': 'created'
        }
        
        try:
            response = requests.get(API_URL, headers=headers, params=params, timeout=30)
            
            if response.status_code != 200:
                print(f"[ERROR HTTP {response.status_code}] No se pudo conectar con la API. Detalle: {response.text}", file=sys.stderr)
                break
                
            json_response = response.json()
            if not json_response.get('ok'):
                print(f"[ERROR API] La respuesta contiene errores: {json_response.get('error')}", file=sys.stderr)
                break
                
        except requests.exceptions.RequestException as e:
            print(f"[ERROR DE CONEXIÓN] Fallo de red: {e}", file=sys.stderr)
            break
        except json.JSONDecodeError:
            print("[ERROR DE PARSEO] La respuesta del servidor no tiene un formato JSON válido.", file=sys.stderr)
            break
            
        data = json_response.get('data') or {}

        # La API devuelve {'tickets': [...], 'count': N, 'limit': N, 'offset': N}
        # (se acepta también una lista plana por compatibilidad)
        if isinstance(data, dict):
            tickets_pagina = data.get('tickets') or []
        elif isinstance(data, list):
            tickets_pagina = data
        else:
            tickets_pagina = []

        if not tickets_pagina:
            # No hay más tickets que procesar en el servidor
            break

        for ticket in tickets_pagina:
            created_str = ticket.get('created')
            if not created_str:
                continue
            
            try:
                # El formato habitual suele ser AAAA-MM-DD HH:MM:SS
                fecha_creacion = datetime.strptime(created_str[:10], "%Y-%m-%d")
                
                # Si el ticket es de 2024 o posterior, lo guardamos
                if fecha_creacion.year >= 2024:
                    tickets_filtrados.append(ticket)
                # Al estar ordenados de forma descendente, en cuanto veamos un ticket del 2023 o anterior,
                # significa que ya hemos procesado todos los tickets del periodo solicitado.
                else:
                    print(f"\nSe ha alcanzado un ticket del año {fecha_creacion.year}. Finalizando descargas.")
                    return tickets_filtrados
            except ValueError as e:
                print(f"[AVISO] No se pudo parsear la fecha del ticket {ticket.get('number')}: {created_str}. Error: {e}", file=sys.stderr)
                continue
                
        print(f"Procesados {offset + len(tickets_pagina)} tickets... (Guardados temporalmente {len(tickets_filtrados)} desde 2024)")

        # Última página: el servidor devuelve menos tickets que el límite pedido
        if len(tickets_pagina) < limit:
            break

        offset += limit
        
    return tickets_filtrados

def obtener_detalle_ticket(number, reintentos=3):
    """Devuelve el TicketDetalle (hilo, usuario, origen) de un ticket, o None si falla."""
    params = {'action': 'tickets.get', 'number': str(number)}

    for intento in range(1, reintentos + 1):
        try:
            response = requests.get(API_URL, headers=headers, params=params, timeout=30)

            if response.status_code == 429:
                espera = 5 * intento
                print(f"[AVISO] Límite de peticiones alcanzado. Esperando {espera}s...", file=sys.stderr)
                time.sleep(espera)
                continue

            if response.status_code != 200:
                print(f"[AVISO] tickets.get {number}: HTTP {response.status_code}", file=sys.stderr)
                return None

            json_response = response.json()
            if not json_response.get('ok'):
                print(f"[AVISO] tickets.get {number}: {json_response.get('error')}", file=sys.stderr)
                return None

            return json_response.get('data')

        except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
            print(f"[AVISO] tickets.get {number} (intento {intento}): {e}", file=sys.stderr)
            time.sleep(2 * intento)

    return None

def enriquecer_con_detalle(tickets, output_filename, pausa=0.0, cada_guardado=200, limite=None):
    """Añade a cada ticket su hilo de mensajes mediante tickets.get.

    `limite` acota cuántos tickets pendientes se piden en esta ejecución; la lista
    completa se guarda siempre, así que nunca se pierden tickets ya descargados.
    """
    total = len(tickets)
    pendientes = sum(1 for t in tickets if not t.get('thread'))
    objetivo = min(pendientes, limite) if limite else pendientes
    sin_hilo = 0
    procesados = 0

    print(f"\nDescargando el hilo de {objetivo} tickets de {total} (una petición por ticket)...\n")

    for i, ticket in enumerate(tickets, 1):
        if ticket.get('thread'):
            continue

        if limite and procesados >= limite:
            break

        detalle = obtener_detalle_ticket(ticket.get('number'))
        procesados += 1

        if detalle:
            ticket['thread'] = detalle.get('thread') or []
            ticket['user'] = detalle.get('user')
            ticket['source'] = detalle.get('source')
        else:
            sin_hilo += 1

        if pausa:
            time.sleep(pausa)

        if procesados % cada_guardado == 0:
            guardar_en_json(tickets, output_filename)
            print(f"  Detalle descargado: {procesados}/{objetivo}")

    guardar_en_json(tickets, output_filename)

    if sin_hilo:
        print(
            f"[AVISO] {sin_hilo} tickets quedaron sin hilo. Vuelve a ejecutar el script: "
            "los ya descargados se conservan y solo se reintentan los pendientes.",
            file=sys.stderr,
        )

    return tickets

def cargar_existente(filename):
    """Índice por número de los tickets ya guardados, para reanudar sin repetir trabajo."""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            datos = json.load(f)
    except (IOError, json.JSONDecodeError):
        return {}

    if not isinstance(datos, list):
        return {}

    return {str(t.get('number')): t for t in datos if isinstance(t, dict)}

def descargar_y_guardar_tickets_desde_2024(output_filename='tickets_desde_2024.json', con_detalle=True, pausa=0.0, limite=None):
    tickets = descargar_lista_tickets()

    # Reanudación: reutiliza los hilos ya descargados en ejecuciones anteriores
    previos = cargar_existente(output_filename)
    for ticket in tickets:
        previo = previos.get(str(ticket.get('number')))
        if previo and previo.get('thread'):
            ticket['thread'] = previo['thread']
            ticket['user'] = previo.get('user')
            ticket['source'] = previo.get('source')

    guardar_en_json(tickets, output_filename)

    if con_detalle:
        enriquecer_con_detalle(tickets, output_filename, pausa=pausa, limite=limite)

    return tickets

def guardar_en_json(datos, filename):
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(datos, f, ensure_ascii=False, indent=2)
        print(f"\n✔ Proceso completado con éxito. Se han guardado {len(datos)} tickets en '{filename}'")
    except IOError as e:
        print(f"[ERROR AL GUARDAR] No se pudo escribir el archivo {filename}: {e}", file=sys.stderr)

def cargar_lista(filename):
    """Carga la lista de tickets ya guardada en disco (fase tickets.list)."""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            datos = json.load(f)
    except FileNotFoundError:
        print(f"[ERROR] No existe '{filename}'. Ejecuta antes la descarga completa.", file=sys.stderr)
        sys.exit(1)
    except (IOError, json.JSONDecodeError) as e:
        print(f"[ERROR] No se pudo leer '{filename}': {e}", file=sys.stderr)
        sys.exit(1)

    if not isinstance(datos, list):
        print(f"[ERROR] '{filename}' no contiene una lista de tickets.", file=sys.stderr)
        sys.exit(1)

    return datos

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Descarga los tickets del CAU (osTicket) desde 2024, con su hilo de mensajes."
    )
    parser.add_argument(
        '--solo-detalle',
        action='store_true',
        help="No repagina tickets.list: usa el JSON existente y va directo a tickets.get (reanudar).",
    )
    parser.add_argument(
        '--limite',
        type=int,
        default=None,
        help="Procesa como máximo N tickets en esta ejecución (útil para pruebas).",
    )
    parser.add_argument(
        '--pausa',
        type=float,
        default=0.0,
        help="Segundos de espera entre peticiones tickets.get (por defecto 0).",
    )
    parser.add_argument(
        '--salida',
        default='tickets_desde_2024.json',
        help="Fichero JSON de salida (por defecto tickets_desde_2024.json).",
    )
    args = parser.parse_args()

    if args.solo_detalle:
        tickets = cargar_lista(args.salida)
        pendientes = sum(1 for t in tickets if not t.get('thread'))
        print(f"Cargados {len(tickets)} tickets de '{args.salida}' ({pendientes} sin hilo).\n")

        enriquecer_con_detalle(tickets, args.salida, pausa=args.pausa, limite=args.limite)
        return tickets

    return descargar_y_guardar_tickets_desde_2024(
        output_filename=args.salida,
        pausa=args.pausa,
        limite=args.limite,
    )

if __name__ == '__main__':
    main()