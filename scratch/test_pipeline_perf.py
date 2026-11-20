import time
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

print('Testing imports...')
t0 = time.time()
import streamlit as st
import plotly
import models.registry
import ui.components
import ui.visualizations
print(f'Imports took {time.time()-t0:.2f}s')

print('Testing system initialization...')
t0 = time.time()
c28 = models.registry.get_system('c28_mb')
silversol = models.registry.get_system('silversol_pb')
print(f'System init took {time.time()-t0:.2f}s')

print('Testing single point prediction...')
t0 = time.time()
p1 = c28.predict_point(50.0, 1.0, 'Sips')
p2 = silversol.predict_point(300.0, 20.0)
print(f'Predictions took {time.time()-t0:.2f}s: C28 Ce={p1["Ce (mg/L)"]:.2f}, Silversol R={p2["Removal (%)"]:.2f}')

print('Testing batch simulation...')
t0 = time.time()
b_df = c28.predict_batch(c0_values=tuple(range(10, 310, 10)), dosages=tuple([0.5, 1.0, 2.0]))
print(f'Batch prediction took {time.time()-t0:.2f}s: {len(b_df)} rows')

print('Testing Plotly figures generation...')
t0 = time.time()
fig1 = ui.visualizations.plot_c28_isotherms(c28, p1['Ce (mg/L)'], p1['qe (mg/g)'])
fig2 = ui.visualizations.plot_c28_dosage_removal_curve(c28, 50.0, 1.0, p1['Removal (%)'])
fig3 = ui.visualizations.plot_silversol_removal_curves(silversol, 300.0, 20.0, p2['Removal (%)'])
fig4 = ui.visualizations.plot_silversol_capacity_curves(silversol, 300.0, 20.0, p2['qe (mg/g)'])
print(f'Plotly figures generation took {time.time()-t0:.2f}s')

print('Testing AppTest...')
from streamlit.testing.v1 import AppTest
t0 = time.time()
app_path = os.path.abspath('app.py')
at = AppTest.from_file(app_path, default_timeout=45)
print(f'AppTest.from_file took {time.time()-t0:.2f}s')
t0 = time.time()
at.run()
print(f'AppTest.run took {time.time()-t0:.2f}s, exceptions: {len(at.exception)}')
if at.exception:
    for e in at.exception:
        print('Exception:', e)
else:
    print('SUCCESS: Streamlit App executed with 0 exceptions!')
