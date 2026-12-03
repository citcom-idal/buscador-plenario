import pathlib, requests

src = pathlib.Path('scripts/API_Tickets.py').read_text(encoding='utf-8')
src = src.replace("tickets = descargar_y_guardar_tickets_desde_2024()", "")
ns = {'__file__': str(pathlib.Path('scripts/API_Tickets.py').resolve()), '__name__': 'prueba'}
exec(compile(src, 'API_Tickets.py', 'exec'), ns)

r = requests.get(ns['API_URL'], headers=ns['headers'],
                 params={'action': 'tickets.list', 'limit': 10, 'offset': 0, 'sort': 'created'},
                 timeout=30)
lista = r.json()['data']['tickets']
ns['enriquecer_con_detalle'](lista, 'tickets_prueba_10.json')
