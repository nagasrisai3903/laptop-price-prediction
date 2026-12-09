"""A local browser interface using Python's standard library HTTP server."""
import argparse
import html
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from statistics import median
from model import CATEGORICAL, NUMERIC, COLUMNS, TARGET, demo_data, read_sql, save_sql, train, positive


def esc(value): return html.escape(str(value), quote=True)


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def page(rows, source, models, metrics, points, params):
    model = models['Ridge']; fields=[]; form={}; error=''; result=''
    for key in CATEGORICAL:
        opts=sorted({r[key] for r in rows if r[key] is not None}); chosen=params.get(key,[model.modes[key]])[0]
        form[key]=chosen
        if chosen not in opts: error='Choose valid categories from the form.'
        fields.append(f'<label>{esc(key.replace("_"," ").title())}<select name="{key}">'+''.join(f'<option value="{esc(o)}"'+(' selected' if o==chosen else '')+'>'+esc(o)+'</option>' for o in opts)+'</select></label>')
    for key in NUMERIC:
        vals=[r[key] for r in rows if r[key] is not None]; lo,hi=min(vals),max(vals); chosen=params.get(key,[str(median(vals))])[0]; number=positive(chosen)
        if number is None or not lo<=number<=hi: error='Numeric inputs must be within the dataset range.'
        form[key]=number
        fields.append(f'<label>{esc(key.replace("_"," ").title())}<input type="number" step="any" required min="{lo}" max="{hi}" name="{key}" value="{esc(chosen)}"></label>')
    if params.get('estimate'):
        result='<div class="result">'+(esc(error) if error else f'Estimated price: ₹{max(0,model.predict([form])[0]):,.0f}')+'</div>'
    metric_table=table(['Model','MAE (INR)','RMSE (INR)','R²'], [[name]+[f'{v:,.3f}' if v is not None else 'N/A' for v in m.values()] for name,m in metrics.items()])
    all_vals=[p[k] for p in points for k in ('actual','predicted')]; lo=min(0,min(all_vals)); hi=max(all_vals); span=max(hi-lo,1)
    coord=lambda x: 45+300*(x-lo)/span
    cy=lambda y: 230-200*(y-lo)/span
    circles=''.join(f'<circle cx="{coord(p["actual"]):.1f}" cy="{cy(p["predicted"]):.1f}" r="2.5" fill="#57b8a6" opacity=".7"/>' for p in points[:500])
    chart='<svg viewBox="0 0 380 270" role="img" aria-label="Actual versus predicted price scatter plot"><path d="M45 30 V230 H345" fill="none" stroke="#8da1b3"/><path d="M45 230 L345 30" stroke="#d6a857" stroke-dasharray="4 4"/>'+circles+'<text x="190" y="260" text-anchor="middle" fill="currentColor">Actual price (INR)</text><text x="14" y="130" transform="rotate(-90 14 130)" text-anchor="middle" fill="currentColor">Predicted price</text></svg>'
    groups=sorted({r['ram_gb'] for r in rows if r['ram_gb'] is not None}); bars=[(g,median([r[TARGET] for r in rows if r['ram_gb']==g])) for g in groups]; maxbar=max(v for _,v in bars)
    ram_chart=''.join(f'<div class="barrow"><span>{g:g} GB</span><div class="track"><div style="width:{100*v/maxbar:.2f}%"></div></div><span>₹{v:,.0f}</span></div>' for g,v in bars[:30])
    warning='Synthetic demo dataset: educational estimates, NOT real market valuations.' if source=='synthetic' else 'Imported dataset: estimates depend on data quality, date and coverage.'
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Laptop Price Prediction</title><style>
    *{box-sizing:border-box}body{margin:0;background:#101820;color:#eef3f6;font:16px system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:28px}h1{font-size:clamp(1.7rem,4vw,2.5rem);margin:0}h2{font-size:1.2rem}p{color:#b9c9d3;line-height:1.5}.note{border-left:3px solid #d6a857;padding:12px;background:#29302d}section{background:#1a2732;border:1px solid #344653;border-radius:12px;padding:20px;margin-top:18px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px}label{display:grid;gap:7px}select,input{background:#101820;border:1px solid #647887;border-radius:6px;color:#eef3f6;padding:10px;width:100%;font:inherit}button{margin-top:18px;padding:12px 22px;background:#57b8a6;border:0;border-radius:7px;color:#102a29;font:inherit;font-weight:700;cursor:pointer}.result{padding:15px;border:1px solid #57b8a6;margin-top:15px;border-radius:7px;font-size:1.2rem}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:.9rem}th,td{text-align:left;border-bottom:1px solid #344653;padding:9px}svg{max-width:100%;width:450px}.barrow{display:flex;gap:12px;align-items:center;margin:8px 0}.barrow span{min-width:72px}.track{height:12px;flex:1;background:#101820;border-radius:6px;overflow:hidden}.track div{height:100%;background:#57b8a6}a{color:#7edac7}</style></head><body><main><h1>Laptop Price Prediction Engine</h1><p>Python · SQLite · Ridge Regression · Local browser dashboard</p>'''+f'<p class="note">{esc(warning)}</p><section><h2>Estimate price</h2><form method="post" action="/"><div class="grid">'+''.join(fields)+'</div><button name="estimate" value="1">Estimate price</button></form>'+result+'</section><section><h2>Model evaluation</h2><p>80/20 holdout split; preprocessing fitted on training data only. Lower MAE and RMSE are better.</p>'+metric_table+chart+'<h2>Median price by RAM</h2>'+ram_chart+'</section><section><h2>SQL dataset</h2>'+f'<p>{len(rows)} rows · showing first 25 · source: {esc(source)}</p>'+table(COLUMNS,[[r[k] for k in COLUMNS] for r in rows[:25]])+'</section></main></body></html>'


def handler_for(rows, source, models, metrics, points):
    class Handler(BaseHTTPRequestHandler):
        def render(self, params):
            data=page(rows,source,models,metrics,points,params).encode('utf-8')
            self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.send_header('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'"); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if urlsplit(self.path).path != '/': self.send_error(404); return
            self.render({})
        def do_POST(self):
            if self.path != '/': self.send_error(404); return
            try: size=int(self.headers.get('Content-Length','0'))
            except ValueError: self.send_error(400); return
            if not 0<size<=8192: self.send_error(400); return
            try: params=parse_qs(self.rfile.read(size).decode('utf-8'),max_num_fields=20)
            except (UnicodeError,ValueError): self.send_error(400); return
            self.render(params)
    return Handler


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--port',type=int,default=8502); parser.add_argument('--db',default='laptops.db'); args=parser.parse_args()
    if not Path(args.db).exists(): save_sql(demo_data(),args.db)
    rows,source=read_sql(args.db); models,metrics,points=train(rows)
    server=HTTPServer(('127.0.0.1',args.port),handler_for(rows,source,models,metrics,points))
    print(f'Laptop dashboard running at http://127.0.0.1:{args.port}',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()

if __name__=='__main__': main()
