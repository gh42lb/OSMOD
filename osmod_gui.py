#!/usr/bin/env python


import json
import time
import sys
import select
import constant as cn
import osmod_constant as ocn
import threading
import debug as db
import FreeSimpleGUI as sg
import numpy as np
import sounddevice as sd
#import matplotlib.pyplot as plt
import ctypes
import platform
import os
import random
import colorsys


from socket import socket, AF_INET, SOCK_STREAM
from app_pipes import AppPipes
from osmod_main import osModem
from queue import Queue
#from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy import signal
from scipy.signal import find_peaks
from osmod_test import OsmodTest
from datetime import datetime, timedelta
"""
MIT License

Copyright (c) 2022-2025 Lawrence Byng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

class FormGui(object):

  window = None
  plotQueue = Queue()
  drawitQueue = Queue()
  spectralDensityQueue = Queue()
  txwindowQueue = Queue()
  debug = db.Debug(ocn.DEBUG_OSMOD)
  net_enabled = False
  net_callback_redirect = None
  disable_timers = False

  """
  debug level 0=off, 1=info, 2=warning, 3=error
  """
  def __init__(self, group_arq, debug):  
    self.osmod = osModem(self)
    self.net_callback_redirect = self.NetCallbackRedirectNull
    return

  def NetCallbackRedirectNull(self, window, values):
    #sys.stdout.write("NetCallbackRedirectNull\n")
    return

  def NetCallbackRedirectReal(self, window, values):
    #sys.stdout.write("NetCallbackRedirectReal\n")
    self.osmod.osmod_net_dispatcher.event_catchall(window, values)
    return

  def TxStatusActive(self):
    sys.stdout.write("TxStatusActive\n")
    self.window['text_transmit_status'].update(text_color="red")
    self.disable_timers = True
    self.window['text_utc_clock'].update("")
    self.window['beacon_clock'].update("")



  def TxStatusInactive(self):
    sys.stdout.write("TxStatusInactive\n")
    self.window['text_transmit_status'].update(text_color="light green")
    self.disable_timers = False

  def RxStatusActive(self):
    sys.stdout.write("RxStatusActive\n")
    self.window['text_receive_status'].update(text_color="red")
    self.disable_timers = True
    self.window['text_utc_clock'].update("")
    self.window['beacon_clock'].update("")

  def RxStatusInactive(self):
    sys.stdout.write("RxStatusInactive\n")
    self.window['text_receive_status'].update(text_color="light green")
    self.disable_timers = False

  def DecodeStatusActive(self):
    sys.stdout.write("RxStatusActive\n")
    self.window['text_decode_status'].update(text_color="red")

  def DecodeStatusInactive(self):
    sys.stdout.write("RxStatusInactive\n")
    self.window['text_decode_status'].update(text_color="light green")

  def plotWaveCanvasPrepare(self, N, data, canvas):
    self.debug.info_message("plotWaveCanvas")
    self.debug.info_message("num points to plot: " + str(N))
    self.debug.info_message("data len: " + str(len(data)))
    plt.figure(figsize=(4,4))
    #plt.figure(figsize=(8,4))
    time = np.linspace(-N/2, N/2, N, endpoint=False)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.grid(True)
    plt.legend()

    fig, ax = plt.subplots()
    ax.set_xlim(-N/2, N/2)
    ax.plot(time, data, label = 'Phase Data')

    return fig

  def plotWaveCanvasDraw(self, fig, canvas):
    figure_canvas = FigureCanvasTkAgg(fig, canvas)
    figure_canvas.draw()
    figure_canvas.get_tk_widget().pack(side='top', fill='both', expand=1)


  """
  def createOsmodNetWindow(self):
    self.layout_osmod_net = [
                          [sg.Button('Repository', key='btn_mainarea_visitgithub')],
                          [sg.MLine("OSMOD NET", size=(64, 20), font=("Courier New", 9),expand_x = True, expand_y=True, disabled = True)], 
                        ] 
    return self.layout_osmod_net
  """



  """
  create the main GUI window
  """

  def createMainTabbedWindow(self, text, js):

    combo_server_or_client = 'Server Listen,Client Connect'.split(',')
    combo_modem_modes  = 'LB28-2-2-100-N,LB28-160-2-2-100-N,LB28-240-2-2-100-N,LB28-2-2-100-N,LB28-160-4-2-100-N,LB28-160-4-2-50-N,LB28-4-2-40-N,LB28-4-2-20-N,LB28-320-8-2-50-N,\
LB28-8-2-10-N,LB28-16-2-15-I,LB28-16-2-10-I,LB28-3200-32-2-15-I,LB28-32-2-10-I,LB28-6400-64-2-15-I,LB28-6400-64-2-15-I3S3,LB28-6400-64-2-15-I3F,LB28-6400-64-2-15-I3E8,\
LB28-12800-128-2-37-I3E8-FEC,LB28-3200-32-2-37-I3E8-FEC,LB28-1600-16-2-37-I3E8-FEC,LB28-2560-8-2-37-I3E8-FEC,LB28-400-8-2-37-I3E8-FEC,LB28-320-8-2-37-I3E8-FEC,\
LB28-800-8-2-37-I3E8-FEC,LB28-6400-64-2-37-I3E8,LB28-6400-64-2-37-I3E8-FEC,LB28-25600-256-2-37-I3E8-FEC,LB28-51200-512-2-37-I3E8-FEC,LB28-102400-1024-2-37-I3E8-FEC,\
LB28-320-8-2-37-I3E8-FEC-FDM,LB28-400-8-2-37-I3E8-FEC-FDM,\
LB28-64-2-15-I,LB28-64-2-10-I,LB28-6400-128-2-15-I,LB28-128-2-15-I,LB28-128-2-10-I,LB28-25600-256-2-15-I,LB28-256-2-15-I,LB28-256-2-10-I,LB28-25600-512-2-15-I,\
LB28-51200-512-2-15-I,LB28-512-2-15-I,LB28-512-2-10-I,LB28-51200-1024-2-15-I,LB28-102400-1024-2-15-I,LB28-1024-2-15-I,LB28-1024-2-10-I,LB28-102400-2048-2-15-I,\
LB28-204800-2048-2-15-I,LB28-2048-2-15-I,LB28-2048-2-10-I'.split(',')
    self.combo_modem_modes = combo_modem_modes

    #combo_modem_prod_modes  = 'TEST,LB28-240-N,LB28-400-I3,LB28-800-I3,LB28-800-I3E,LB28-800-I3E-FEC,LB28-800-I3-HFM,LB28-800-I3-FEC,LB28-1600-I3,LB28-1600-I3E,LB28-1600-I3-FEC,LB28-1600-I3E-FEC,LB28-3200-I3,LB28-3200-I3E,LB28-3200-I3-FEC,LB28-3200-I3E-FEC,LB28-6400-I3,LB28-6400-I3-DP,LB28-6400-I3E,LB28-12800-I3,LB28-12800-I3E,LB28-25600-I3,LB28-25600-I3E,LB28-51200-I3'.split(',')

    """ TEST """
    #combo_modem_prod_modes  = 'LB28-400-I3,LB28-400-I3-FC10,LB28-800-I3,LB28-800-I3-FC10,LB28-800-I3-FC10-VFEC,LB28-800-I3-HFM,LB28-1600-I3,LB28-1600-I3-FC10,LB28-1600-I3-FC10-VFEC,LB28-1600-I3-FC10-LFEC,LB28-1600-I3-FC15,LB28-1600-I3-FC20,LB28-1600-I3-FC25,LB28-1600-I3-FC40,LB28-1600-I3-FC50,LB28-1600-I3-FC80,LB28-1600-I3-FC100,LB28-1600-I3-VFEC,LB28-3200-I3,LB28-3200-I3-FC10,LB28-3200-I3-FC40,LB28-3200-I3-FC50,LB28-3200-I3-FC40-VFEC,LB28-3200-I3-FC40-LFEC,LB28-3200-I3-FC10-VFEC,LB28-3200-I3-FC10-LFEC,LB28-3200-I3-VFEC,LB28-6400-I3,LB28-6400-I3-FC1,LB28-6400-I3-FC2,LB28-6400-I3-FC3,LB28-6400-I3-FC4,LB28-6400-I3-FC5,LB28-6400-I3-FC10,LB28-6400-I3-FC15,LB28-6400-I3-FC40,LB28-6400-I3-FC50,LB28-6400-I3-FC10-VFEC,LB28-6400-I3-DP,LB28-12800-I3,LB28-12800-I3-FC10,LB28-12800-I3-FC40,LB28-12800-I3-FC10-VFEC,LB28-25600-I3,LB28-25600-I3-FC10,LB28-25600-I3-FC40,LB28-51200-I3-FC40'.split(',')
    """ LIVE """
    combo_modem_prod_modes  = 'LB28-240-I3-FF50-48K,LB28-300-I3-FF50-48K,LB28-360-I3-FF50-48K,LB28-420-I3-FF38-48K,LB28-480-I3-FF25,LB28-480-I3-FF38,LB28-480-I3-FF38-VC,LB28-480-I3-FF38-HFM4,LB28-560-I3-FF35,LB28-560-I3-FF38,LB28-560-I3-FF40,LB28-560-I3-FF42,LB28-560-I3-FF42-VC,LB28-600-I3-FF25,LB28-600-I3-FC38,LB28-600-I3-FF38,LB28-600-I3-FF38-HFM4,LB28-600-I3-FF38-VC,LB28-700-I3-FF20,LB28-700-I3-FF38,LB28-700-I3-FF38-VC,LB28-800-I3-FF20,LB28-800-I3-FF20-VC,LB28-800-I3-FF20-HFM4,LB28-800-I3-FF25,LB28-800-I3-FF25-VC,LB28-800-I3-FF25-VCE,LB28-800-I3-FF25-HFM4,LB28-800-I3-FF38,LB28-800-I3-FF38-HFM4,LB28-800-I3-FF38-VC,LB28-960-I3-FF25,LB28-960-I3-FF25-HFM4,LB28-1200-I3-FF25,LB28-1200-I3-FF25-HFM4,LB28-1200-I3-FC38,LB28-1200-I3-FC38-VC,LB28-1200-I3-FF40,LB28-1200-I3-FF40-VC,LB28-1200-I3-FF40-VCE,LB28-1600-I3-FC10,LB28-1600-I3-FC20,LB28-1600-I3-FF25,LB28-1600-I3-FF25-VCE,LB28-1600-I3-FF40,LB28-1600-I3-FF40-VC,LB28-1600-I3-FF40-VCE,LB28-1600-I3-FF50,LB28-1600-I3-FF50-VCE,LB28-1800-I3-FC38,LB28-1800-I3-FC38-VC,LB28-1800-I3-FC38-VCE,LB28-2400-I3-FC38,LB28-2400-I3-FC38-VCE,LB28-2400-I3-FF40,LB28-2400-I3-FF40-VC,LB28-2400-I3-FF40-VCE,LB28-3200-I3-FC10,LB28-3200-I3-FF10,LB28-3200-I3-FC16,LB28-3200-I3-FF16,LB28-3200-I3-FC20,LB28-3200-I3-FC25,LB28-3200-I3-FF25,LB28-3200-I3-FF25-VCE,LB28-3200-I3-FC40,LB28-3200-I3-FF40,LB28-3200-I3-FF40-VC,LB28-3200-I3-FF40-VCE,LB28-3200-I3-FC50,LB28-4800-I3-FF25,LB28-4800-I3-FF40,LB28-4800-I3-FF40-VC,LB28-4800-I3-FF40-VCE,LB28-6400-I3,LB28-6400-I3-FC10,LB28-6400-I3-FC16,LB28-6400-I3-FC20,LB28-6400-I3-FC25,LB28-6400-I3-FC25-CE,LB28-6400-I3-FC25-VCE,LB28-6400-I3-FC40,LB28-6400-I3-FF40,LB28-6400-I3-FF40-VC,LB28-6400-I3-FF40-VCE,LB28-6400-I3-FC50,LB28-12800-I3,LB28-12800-I3-FC5,LB28-12800-I3-FC10,LB28-12800-I3-FC20,LB28-12800-I3-FC40,LB28-12800-I3-FF40,LB28-25600-I3-FC5,LB28-25600-I3-FC10,LB28-25600-I3-FC20,LB28-25600-I3-FC40,LB28-25600-I3-FF40,LB28-51200-I3-FF40,LB28-102400-I3-FF40,LB28-204800-I3-FF40'.split(',')

    self.combo_modem_prod_modes_squelch_NonCRC    = 'LB28-240-I3-FF50-48K,LB28-300-I3-FF50-48K,LB28-360-I3-FF50-48K,LB28-420-I3-FF38-48K,LB28-480-I3-FF25,LB28-480-I3-FF38,LB28-480-I3-FF38-HFM4,LB28-560-I3-FF35,LB28-560-I3-FF38,LB28-560-I3-FF40,LB28-560-I3-FF42,LB28-600-I3-FF25,LB28-600-I3-FC38,LB28-600-I3-FF38,LB28-600-I3-FF38-HFM4,LB28-700-I3-FF20,LB28-700-I3-FF38,LB28-800-I3-FF20,LB28-800-I3-FF20-HFM4,LB28-800-I3-FF25,LB28-800-I3-FF25-HFM4,LB28-800-I3-FF38,LB28-800-I3-FF38-HFM4,LB28-960-I3-FF25,LB28-960-I3-FF25-HFM4,LB28-1200-I3-FF25,LB28-1200-I3-FF25-HFM4,LB28-1200-I3-FC38,LB28-1200-I3-FF40,LB28-1600-I3-FC10,LB28-1600-I3-FC20,LB28-1600-I3-FF25,LB28-1600-I3-FF40,LB28-1600-I3-FF50,LB28-1800-I3-FC38,LB28-2400-I3-FC38,LB28-2400-I3-FF40,LB28-3200-I3-FC10,LB28-3200-I3-FF10,LB28-3200-I3-FC16,LB28-3200-I3-FF16,LB28-3200-I3-FC20,LB28-3200-I3-FC25,LB28-3200-I3-FF25,LB28-3200-I3-FC40,LB28-3200-I3-FF40,LB28-3200-I3-FC50,LB28-4800-I3-FF25,LB28-4800-I3-FF40,LB28-6400-I3,LB28-6400-I3-FC10,LB28-6400-I3-FC16,LB28-6400-I3-FC20,LB28-6400-I3-FC25,LB28-6400-I3-FC40,LB28-6400-I3-FF40,LB28-6400-I3-FC50,LB28-12800-I3,LB28-12800-I3-FC5,LB28-12800-I3-FC10,LB28-12800-I3-FC20,LB28-12800-I3-FC40,LB28-12800-I3-FF40,LB28-25600-I3-FC5,LB28-25600-I3-FC10,LB28-25600-I3-FC20,LB28-25600-I3-FC40,LB28-25600-I3-FF40,LB28-51200-I3-FF40,LB28-102400-I3-FF40,LB28-204800-I3-FF40'.split(',')
    self.combo_modem_prod_modes_squelch_VC   = 'LB28-480-I3-FF38-VC,LB28-560-I3-FF42-VC,LB28-600-I3-FF38-VC,LB28-700-I3-FF38-VC,LB28-800-I3-FF20-VC,LB28-800-I3-FF25-VC,LB28-800-I3-FF38-VC,LB28-1200-I3-FC38-VC,LB28-1200-I3-FF40-VC,LB28-1600-I3-FF40-VC,LB28-1800-I3-FC38-VC,LB28-2400-I3-FF40-VC,LB28-3200-I3-FF40-VC,LB28-4800-I3-FF40-VC,LB28-6400-I3-FF40-VC,'.split(',')
    self.combo_modem_prod_modes_squelch_VCE  = 'LB28-800-I3-FF25-VCE,LB28-1200-I3-FF40-VCE,LB28-1600-I3-FF25-VCE,LB28-1600-I3-FF40-VCE,LB28-1600-I3-FF50-VCE,LB28-1800-I3-FC38-VCE,LB28-2400-I3-FC38-VCE,LB28-2400-I3-FF40-VCE,LB28-3200-I3-FF25-VCE,LB28-3200-I3-FF40-VCE,LB28-4800-I3-FF40-VCE,LB28-6400-I3-FC25-VCE,LB28-6400-I3-FF40-VCE,'.split(',')

    self.combo_modem_prod_modes_rx_sync_VC        = 'LB28-700-I3-FF38-VC,LB28-800-I3-FF25-VC,LB28-1200-I3-FF40-VC,LB28-1600-I3-FF40-VC,LB28-2400-I3-FF40-VC,LB28-3200-I3-FF40-VC,LB28-4800-I3-FF40-VC,LB28-6400-I3-FF40-VC'.split(',')
    self.combo_modem_prod_modes_rx_sync_VCE       = 'LB28-800-I3-FF25-VCE,LB28-1200-I3-FF40-VCE,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FF40-VCE,LB28-3200-I3-FF40-VCE,LB28-4800-I3-FF40-VCE,LB28-6400-I3-FF40-VCE'.split(',')
    self.combo_modem_prod_modes_rx_sync_20_sec    = 'LB28-480-I3-FF25,LB28-560-I3-FF42,LB28-700-I3-FF38,LB28-700-I3-FF38-VC,LB28-800-I3-FF25,LB28-800-I3-FF25-VCE'.split(',')
    self.combo_modem_prod_modes_rx_sync_30_sec    = 'LB28-1200-I3-FF40-VCE,LB28-1600-I3-FF40,LB28-1600-I3-FF40-VCE'.split(',')
    self.combo_modem_prod_modes_rx_sync_1_min     = 'LB28-1200-I3-FF40-VCE,LB28-1600-I3-FF40,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FF40-VCE,LB28-3200-I3-FF40,LB28-3200-I3-FF40-VCE,LB28-4800-I3-FF40'.split(',')
    self.combo_modem_prod_modes_rx_sync_2_min     = 'LB28-480-I3-FF25,LB28-560-I3-FF42,LB28-700-I3-FF38,LB28-700-I3-FF38-VC,LB28-800-I3-FF25,LB28-800-I3-FF25-VCE,LB28-1200-I3-FF40-VCE,LB28-1600-I3-FF40,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FF40-VCE,LB28-3200-I3-FF40,LB28-3200-I3-FF40-VCE,LB28-4800-I3-FF40,LB28-4800-I3-FF40-VCE,LB28-6400-I3-FF40,LB28-6400-I3-FF40-VCE'.split(',')

    #self.combo_modem_prod_modes_beacon_1_minute   = 'LB28-480-I3-FF25,LB28-560-I3-FF42,LB28-700-I3-FF38,LB28-700-I3-FF38-VC,LB28-800-I3-FF25,LB28-800-I3-FF25-VCE,LB28-1200-I3-FF40-VCE,LB28-1600-I3-FF40,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FF40-VCE,LB28-3200-I3-FF40,LB28-3200-I3-FF40-VCE,LB28-4800-I3-FF40'.split(',')

    self.combo_modem_prod_modes_beacon_VC         = 'LB28-700-I3-FF38-VC,LB28-800-I3-FF25-VC,LB28-1200-I3-FF40-VC,LB28-1600-I3-FF40-VC,LB28-2400-I3-FF40-VC,LB28-3200-I3-FF40-VC'.split(',')
    self.combo_modem_prod_modes_beacon_VCE        = 'LB28-800-I3-FF25-VCE,LB28-1200-I3-FF40-VCE,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FF40-VCE,LB28-3200-I3-FF40-VCE'.split(',')
    self.combo_modem_prod_modes_beacon_5_minutes  = 'LB28-480-I3-FF25,LB28-560-I3-FF42,LB28-700-I3-FF38,LB28-700-I3-FF38-VC,LB28-800-I3-FF25,LB28-800-I3-FF25-VCE,LB28-1200-I3-FF40-VCE,LB28-1600-I3-FF40,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FF40-VCE,LB28-3200-I3-FF40,LB28-3200-I3-FF40-VCE,LB28-4800-I3-FF40'.split(',')
    self.combo_modem_prod_modes_beacon_10_minutes = 'LB28-1600-I3-FF25-VCE,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FC38-VCE,LB28-3200-I3-FF25-VCE,LB28-3200-I3-FF40-VCE,LB28-6400-I3-FC25-VCE'.split(',')
    self.combo_modem_prod_modes_beacon_15_minutes = 'LB28-1600-I3-FF25-VCE,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FC38-VCE,LB28-3200-I3-FF25-VCE,LB28-3200-I3-FF40-VCE,LB28-6400-I3-FC25-VCE'.split(',')
    self.combo_modem_prod_modes_beacon_30_minutes = 'LB28-1600-I3-FF25-VCE,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FC38-VCE,LB28-3200-I3-FF25-VCE,LB28-3200-I3-FF40-VCE,LB28-6400-I3-FC25-VCE'.split(',')
    self.combo_modem_prod_modes_beacon_45_minutes = 'LB28-1600-I3-FF25-VCE,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FC38-VCE,LB28-3200-I3-FF25-VCE,LB28-3200-I3-FF40-VCE,LB28-6400-I3-FC25-VCE'.split(',')
    self.combo_modem_prod_modes_beacon_1_hour     = 'LB28-1600-I3-FF25-VCE,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FC38-VCE,LB28-3200-I3-FF25-VCE,LB28-3200-I3-FF40-VCE,LB28-6400-I3-FC25-VCE'.split(',')
    self.combo_modem_prod_modes_beacon_2_hours    = 'LB28-1600-I3-FF25-VCE,LB28-1600-I3-FF40-VCE,LB28-2400-I3-FC38-VCE,LB28-3200-I3-FF25-VCE,LB28-3200-I3-FF40-VCE,LB28-6400-I3-FC25-VCE'.split(',')




    self.combo_modem_prod_modes = combo_modem_prod_modes

    #self.combo_modem_prod_modes_15_seconds = 'LB28-1600-I3,LB28-1600-I3E,LB28-1600-I3-FEC,LB28-1600-I3E-FEC,LB28-3200-I3'.split(',')
    #self.combo_modem_prod_modes_30_seconds = 'LB28-1600-I3,LB28-1600-I3E,LB28-1600-I3-FEC,LB28-1600-I3E-FEC,LB28-3200-I3'.split(',')
    #self.combo_modem_prod_modes_1_minute   = 'LB28-1600-I3,LB28-1600-I3E,LB28-1600-I3-FEC,LB28-1600-I3E-FEC,LB28-3200-I3'.split(',')
    #self.combo_modem_prod_modes_2_minutes  = 'LB28-1600-I3,LB28-1600-I3E,LB28-1600-I3-FEC,LB28-1600-I3E-FEC,LB28-3200-I3'.split(',')
    #self.combo_modem_prod_modes_4_minutes  = 'LB28-1600-I3,LB28-1600-I3E,LB28-1600-I3-FEC,LB28-1600-I3E-FEC,LB28-3200-I3'.split(',')


    combo_timing_choices = '15 Seconds,30 Seconds,1 Minute,2 Minutes,4 Minutes'.split(',')

    combo_analysis_chart_options = 'X:BER Y:Eb/N0,X:BER Y:SNR,X:Eb/N0 Y:BER,X:SNR Y:BER,X:CPS Y:Eb/No,X:ChunkSize Y:Eb/N0,X:CPS Y:BER,X:CPS Y:Eb/N0+ABS(Eb/N0)*BER,X:AWGN Y:BER,X:Rotation Y:Pulse Train Length,X:Rotation Lo Y:Rotation Hi,X:BER Y:Pulse Train Sigma,X:Pulse Train Sigma Y:Pulse Train Length,X:Eb / N0 (dB) Y:Pulse Train Sigma,X:Pulse Train Length Y:Disposition,X:BER Y:Disposition,X:DC Shift Y:BER'.split(',')

    combo_simulator_chart_options = 'Intra Triple,Single'.split(',')

    combo_analysis_compareitem_options = 'Eb/N0,BER,BPS,CPS,Chunk Size,SNR,Noise Factor,Pattern Type,AWGN'.split(',')

    combo_standingwave_pattern_options = 'A-B,A-C,A-D,A-E,B-C,B-D,B-E,C-D,C-E,D-E,A-A,B-B,C-C,D-D,E-E'.split(',')
    self.combo_standingwave_pattern_options = combo_standingwave_pattern_options

    combo_standingwave_patterns = 'Pattern 1,Pattern 2,Pattern 3,Pattern 4,Pattern 5,Pattern 6,Pattern 7,Pattern 8,Pattern 9,Pattern 10,\
Pattern 11,Pattern 12,Pattern 13,Pattern 14,Pattern 15,Pattern 16,Pattern 17,Pattern 18,Pattern 19,Pattern 20,Pattern 21,\
Pattern 22,Pattern 23,Pattern 24,Pattern 25,Pattern 26,Pattern 27,Pattern 28,Pattern 29,Pattern 30,Pattern 31,Pattern 32,\
Pattern 33,Pattern 34,Pattern 35,Pattern 36,Pattern 37,Pattern 38,Pattern 39,Pattern 40,Pattern 41,Pattern 42,Pattern 43,\
Pattern 44,Pattern 45,Pattern 46,Pattern 47,Pattern 48,Pattern 49,Pattern 50'.split(',')

    self.combo_standingwave_patterns = combo_standingwave_patterns

    combo_legend_options = 'Mode,Pattern Type,SW Location,Preset Pattern,RRC Alpha & T,AWGN Range,Rotation Lo Hi,Pulse Train Length,Pulse Train Sigma,Pulse Start Sigma,Pulse Start Envelope Sigma,BER Range,BER Range All,DC Shift,Generator Polynomials,LDPC SNR,FDM Separator,Costas K1 & K2,Costas Damping & Loop BW,Padding Character,FFT Filter,FFT Interpolate,DWS & Skew'.split(',')

    combo_filter1_matchtypes = 'Mode Name ==,Pattern Type ==,Preset Pattern ==,AWGN ==,Pulse Shape ==,Pulse Train Length ==,Disposition =='.split(',')

    #combo_plotpulsetraintypes = 'Test,Smoothed Signal,Block Offsets,Block Offsets Half,Block Offsets Fourth,Block Offsets Fourth b,Interpolated Pulse Offsets,Dominant Series 1'.split(',')
    combo_plotpulsetraintypes = 'Refresh'.split(',')

    combo_test_routines = 'Calculate Phase Angles,Interpolation,Calculate Rotation Tables,Calculate RTab All Freq,Calculate Normalized Rotation Tables,Calculate Constellation Shift Tables,Compare Modes,Translate Outbound,Translate Inbound,Solve FFT Filter,Solve FFT Interpolate,Solve Standing Wave,Solve RRC Alpha T,Solve DCS,Solve All'.split(',')

    combo_analysis_compare_operator = '=,>,<'.split(',')

    combo_chart_options = 'Before Mean Average,After Mean Average,Both,FFT,EXP,Phase Error,Frequency & EXP,EXP Intra Triple,Chart Data Dictionary'.split(',')

    combo_audio_sample_options = 'sampled_audio.wav,perfect_sampled_audio.wav,sampled_audio_saved.wav,audio_sample_1.wav,audio_sample_2.wav,audio_sample_3.wav,audio_sample_4.wav,audio_sample_5.wav,audio_sample_6.wav,audio_sample_7.wav,audio_sample_8.wav,audio_sample_9.wav,audio_sample_10.wav,audio_sample_11.wav,audio_sample_12.wav,audio_sample_13.wav,audio_sample_14.wav,audio_sample_15.wav'.split(',')

    combo_splinecharttypes = 'B-Spline,Cubic-Spline,Pchip,Chebyshev'.split(',')

    combo_dopplercurvefittypes = 'B-Spline,Cubic-Spline,Pchip,Chebyshev'.split(',')

    combo_downconvert_options = 'costas_loop,fast'.split(',')

    combo_noise_modes  = '2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10'.split(',')

    combo_intra_combine_options = 'Type 1,Type 2,Type 3,Type 4,Type 5,Type 6,Type 7,Type 8,Type 9,Type 10'.split(',')

    combo_intra_extract_options = 'Type 1,Type 2,Type 3,Type 4,Type 5,Type 6,Type 7'.split(',')

    combo_chunk_options  = '5,10,15,20,25,30,35,40,45,50'.split(',')

    combo_align_options  = '5,10,15,20,25,30,35,40,45,50,100'.split(',')

    combo_separation_options  = '5,10,15,20,25,30,35,40,45,50,100'.split(',')

    combo_text_options  = '0:cq,1:cqcq,2:cqcqcq,3:peter piper,4:jack be nimble,5:row row row,6:hickory dickory,7:its raining,8:jack and jill,9:humpty dumpty,10:wise old owl,11:hey diddle diddle,12:baa baa,13:twinkle twinkle,14:on a boat,15:queen of hearts,16:QUEEN OF HEARTS'.split(',')

    combo_random_choice_options = 'AWGN Factor,I3 Standing Wave,I3 Pattern,RRC Alpha & T,Gaussian Sigma,Test Pulse Shape,Best Pulse Shape,Pulse Train Sigma,Pulse Start Sigma,Pulse Start Envelope Sigma,Padding Character,FFT Filter,FFT Interpolate,Test Standing Wave,Downconvert Shift,Best Pulse Shapes,FEC Generator Polynomials,Test FEC Generator Polynomials,Best FEC Generator Polynomials,LDPC SNR,FDM Separation & DCS,Test DCS,Costas K1 & K2,Costas Damping & Loop BW,DWS & Skew,Doppler Params'.split(',')

    combo_modem_message_lengths = '16,32,64,128,256,512,1024'.split(',')

    combo_lds_converge_options = 'Stop,25%,50%,75%,100%,5 Seconds,10 Seconds,30 Seconds'.split(',')

    combo_re_decode_selector = '0,1,2,3,4,5,6,7,8'.split(',')

    combo_crc_filter_types = 'Non-CRC,CRC,VC,VCE'.split(',')

    #combo_searchspan_selector = 'Off,+- 50 Hz,+- 100 Hz,+- 250 Hz,+- 500 Hz,2500 Hz'.split(',')
    combo_searchspan_selector = 'Off,+- 50 Hz,+- 100 Hz'.split(',')
    self.combo_searchspan_selector_squelch = 'Off,+- 50 Hz,+- 100 Hz'.split(',')
    self.combo_searchspan_selector_timesync = '+- 250 Hz,+- 500 Hz,2500 Hz'.split(',')
    self.combo_searchspan_selector_beacon = '+- 250 Hz,+- 500 Hz,2500 Hz'.split(',')

    combo_fdmpairlevel_options  = 'Scale 1,Scale 2,Scale 3'.split(',')

    combo_extrapolate  = 'Single,Multi Low,Multi Medium,Multi High'.split(',')
    self.combo_extrapolate = combo_extrapolate

    combo_txrx_choices = 'Tx Only,Tx + Rx'.split(',')

    combo_beacon_timer_interval  = '--Off--,5 Minutes,10 Minutes,15 Minutes,30 Minutes,45 Minutes'.split(',')
    #combo_beacon_type = 'General Beacon,p2pip Node,p2pip Gateway,Message Store'.split(',')
    combo_beacon_type = 'General Beacon'.split(',')
    self.combo_beacon_timer_interval = combo_beacon_timer_interval

    combo_beacon_one_in_n = '1 in 5,1 in 10,1 in 20'.split(',')

    combo_syncmsg_timer_interval  = '--Off--,20 Seconds,30 Seconds,1 Minute'.split(',')



    #combo_modem_devices = 'tes1,tes2,tes3'.split(',')

    devices_string = ""
    devices = sd.query_devices()
    default_input_device_index = 0
    default_output_device_index = 0
    index_counter = 0
    for device in devices:
      if devices_string != "":
        devices_string = devices_string + ","
      device_name = str(device['name'])
      devices_string = devices_string + device_name

      if "Output" in device_name or "Speaker" in device_name:
        default_output_device_index = index_counter
      elif "Input" in device_name or "Microphone" in device_name:
        default_input_device_index = index_counter

      index_counter = index_counter + 1

    combo_modem_devices = devices_string.split(',')



    sg.theme('DarkGrey8')

    os_name = os.name
    self.debug.info_message("os_name: " + str(os_name))
    platform_system = platform.system()
    self.debug.info_message("platform_system: " + str(platform_system))
    platform_info = platform.uname()
    self.debug.info_message("platform_info: " + str(platform_info))
    node_name = platform.node()
    self.debug.info_message("node_name: " + str(node_name))
    sys_platform = sys.platform
    self.debug.info_message("sys_platform: " + str(sys_platform))
    machine_name = platform.uname().machine
    self.debug.info_message("machine_name: " + str(machine_name))
    system_name = platform.uname().system
    self.debug.info_message("system_name: " + str(system_name))

    optimize_library_name = 'lb28_compiled_' + str(sys_platform) + '_' + str(node_name)
    directory = str(os.getcwd())
    full_library_name = str(directory) +'/' + str(optimize_library_name) + '.so'
    self.debug.info_message("attempting to load optimization library: " + full_library_name)

    self.osmod.use_compiled_c_code = False

    try:
      self.osmod.compiled_lib = ctypes.CDLL(full_library_name)
      self.debug.info_message("lb28 compiled library: " + full_library_name + " loaded successfully.")
      self.loaded_compiled_library = True
    except:
      """ fallback option...aka plan B """
      try:
        optimize_library_name = 'lb28_compiled_' + str(sys_platform) + '_' + str(machine_name)
        full_library_name = str(directory) +'/' + str(optimize_library_name) + '.so'
        self.osmod.compiled_lib = ctypes.CDLL(full_library_name)
        self.debug.info_message("lb28 compiled library: " + full_library_name + " loaded successfully.")
        self.loaded_compiled_library = True

      except:
        self.debug.error_message("Unable to load lb28 compiled library: " + full_library_name + '. Error:' + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ))
        self.loaded_compiled_library = False

    if self.loaded_compiled_library == True:
      #combo_code_options  = 'interpreted python,compiled c'.split(',')
      combo_code_options  = 'compiled c,interpreted python'.split(',')
      self.osmod.use_compiled_c_code = True
    else:
      combo_code_options  = 'interpreted python'.split(',')


    about_text = '\n\
                      OSMOD de WH6GGO v0.4.5 Alpha - Open Source Modem Test and Reference Platform for LB28 Modulation.  \n\
\n\
\n\
\n\
Open Source MODem (OSMOD) License\n\
\n\
Copyright (c) 2022-2026 Lawrence Byng\n\
\n\
Permission is hereby granted, free of charge, to any person obtaining a copy\n\
of this software and associated documentation files (the "Software"), to deal\n\
in the Software without restriction, including without limitation the rights\n\
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell\n\
copies of the Software, and to permit persons to whom the Software is\n\
furnished to do so, subject to the following conditions:\n\
\n\
The above copyright notice and this permission notice shall be included in all\n\
copies or substantial portions of the Software.\n\
\n\
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\n\
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\n\
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\n\
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\n\
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\n\
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\n\
SOFTWARE.\n\
\n\
'                                                                         




    self.layout_phase_charts = [


                        [sg.Frame('Chart 1', [

                          #[sg.Canvas(key='chart_canvas_oneoffour', size=(100, 50), expand_x=True, expand_y=False)],
                          [sg.Graph(key='chart_canvas_oneoffour', canvas_size = (1200, 200), graph_bottom_left=(0,0), graph_top_right = (1000, 250), background_color='white', expand_x=False, expand_y=False)],

                        ], size=(1200, 220) )],

                        [sg.Frame('Chart 2', [

                          #[sg.Canvas(key='chart_canvas_twooffour', size=(11, 100), expand_x=True, expand_y=False)],
                          [sg.Graph(key='chart_canvas_twooffour', canvas_size = (1200, 200), graph_bottom_left=(0,0), graph_top_right = (1000, 250), background_color='white', expand_x=False, expand_y=False)],

                        ], size=(1200, 220) )],

                        [sg.Frame('Chart 3', [

                          #[sg.Canvas(key='chart_canvas_twooffour', size=(11, 100), expand_x=True, expand_y=False)],
                          [sg.Graph(key='chart_canvas_threeoffour', canvas_size = (1200, 200), graph_bottom_left=(0,0), graph_top_right = (1000, 250), background_color='white', expand_x=False, expand_y=False)],

                        ], size=(1200, 220) )],

                        [sg.Frame('Chart 4', [

                          #[sg.Canvas(key='chart_canvas_twooffour', size=(11, 100), expand_x=True, expand_y=False)],
                          [sg.Graph(key='chart_canvas_fouroffour', canvas_size = (1200, 200), graph_bottom_left=(0,0), graph_top_right = (1000, 250), background_color='white', expand_x=False, expand_y=False)],

                        ], size=(1200, 220) )],


                        ] 


    self.layout_wave_charts = [

                        [ sg.Frame('Wave Data 1', [

                          [sg.Slider(range=(1,1000), default_value = 1, orientation='h', resolution=0.01, expand_x = True, enable_events = True, key='slider_chart1_xmag')],
                          [sg.Slider(range=(1,99), default_value = 1, orientation='h', resolution=0.01, expand_x = True, enable_events = True, key='slider_chart2_xmag')],

                          [sg.Graph(key='graph_wavedata1', canvas_size = (1100, 200), graph_bottom_left=(0,0), graph_top_right = (1000, 250), background_color='white', expand_x=False, expand_y=False),

                           sg.Slider(range=(0.01,100), default_value = 25, orientation='v', resolution=0.01, expand_y = True, enable_events = True, key='slider_chart1_ymag')],

                        ], size=(1200, 270) )],

                        [ sg.Frame('Wave Data 2', [


                          [sg.Graph(key='graph_wavedata2', canvas_size = (1100, 200), graph_bottom_left=(0,0), graph_top_right = (1000, 250), background_color='white', expand_x=False, expand_y=False),

                           sg.Slider(range=(0.01,100), default_value = 25, orientation='v', resolution=0.01, expand_y = True, enable_events = True, key='slider_chart2_ymag')],

                        ], size=(1200, 270) )],


                        ] 


    self.layout_pulsetrain_charts = [

                        [sg.Button('Plot Chart', size=(10, 1), key='btn_plot_pulsetrainchart'),
                         sg.Combo(combo_plotpulsetraintypes, key='combo_plotpulsetraintype', default_value=combo_plotpulsetraintypes[0], enable_events=True),
                         sg.Button('Erase Chart', size=(10, 1), key='btn_erasechart'),
                         sg.Button('Spline', size=(10, 1), key='btn_plotsplinechart'),
                         sg.Combo(combo_splinecharttypes, key='combo_splinetype', default_value=combo_splinecharttypes[3], enable_events=True),
                         sg.InputText('12', key='in_analysissplinesmoothvalue', size=(20, 1), enable_events=True)],




                        [ sg.Frame('Pulse Train Data 1', [

                          #[sg.Slider(range=(1,1000), default_value = 1, orientation='h', resolution=0.01, expand_x = True, enable_events = True, key='slider_chart1_xmag')],
                          #[sg.Slider(range=(1,99), default_value = 1, orientation='h', resolution=0.01, expand_x = True, enable_events = True, key='slider_chart2_xmag')],

                          [sg.Graph(key='graph_pulsetraindata1', canvas_size = (1100, 430), graph_bottom_left=(0,0), graph_top_right = (1000, 500), background_color='white', expand_x=False, expand_y=False)],

                           #sg.Slider(range=(0.01,100), default_value = 25, orientation='v', resolution=0.01, expand_y = True, enable_events = True, key='slider_chart1_ymag')],

                        ], size=(1200, 460) )],

                        [ sg.Frame('Pulse Train Data 2', [


                          [sg.Graph(key='graph_pulsetraindata2', canvas_size = (1100, 430), graph_bottom_left=(0,0), graph_top_right = (1000, 500), background_color='white', expand_x=False, expand_y=False)],

                           #sg.Slider(range=(0.01,100), default_value = 25, orientation='v', resolution=0.01, expand_y = True, enable_events = True, key='slider_chart2_ymag')],

                        ], size=(1200, 460) )],


                        ] 


    self.layout_analysis_charts = [

                        [ sg.Frame('Alanlysis_data', [

                          [sg.Button('Plot Results', size=(10, 1), key='btn_plot_results'),
                           sg.Combo(combo_analysis_chart_options, key='option_analysis_chart_types', default_value=combo_analysis_chart_options[0] ),

                           sg.Frame('Filter 1', [
                           [sg.CBox('', key='cb_analysis_filter1', default=False ),
                           sg.Combo(combo_filter1_matchtypes, key='combo_filter1_matchtype', default_value=combo_filter1_matchtypes[0], enable_events=True),
                           sg.Combo(combo_modem_modes, key='combo_analysis_modes', default_value=combo_modem_modes[0], enable_events=True, readonly=True),
                           sg.Button('Add', key='btn_analysisaddmatchtable'),
                           sg.Button('Clear', key='btn_analysisclearmatchtable')],
                           ], size=(580, 50) )],


                          [sg.Frame('Filter 2', [
                           [sg.CBox('', key='cb_analysis_filter2', default=True ),
                           sg.Combo(combo_analysis_compareitem_options, key='combo_analysis_itemtocompare', default_value=combo_analysis_compareitem_options[1], enable_events=True),
                           sg.Combo(combo_analysis_compare_operator, key='combo_analysis_campare_operator', default_value=combo_analysis_compare_operator[2], enable_events=True),
                           sg.InputText('0.05', key='in_analysis_comparewithvalue', size=(20, 1), enable_events=True)],
                           ], size=(380, 50) ),
                           sg.InputText('0', key='in_analysislegendoccurences', size=(10, 1), enable_events=True),
                           sg.CBox('Display Grid', key='cb_analysis_show_grid', default=False ),
                           sg.Text('Filter 1 Values: ', key='text_analysisfilter1values')],


                          [sg.Text('Legend: '),
                           sg.Combo(combo_legend_options, key='combo_analysis_legend', default_value=combo_legend_options[0], enable_events=True),
                           sg.CBox('filter true if 3 in a row', key='cb_analysis_three_in_a_row', default=False ),
                           sg.InputText('osmod_v0-1-0_results_data.csv', key='in_analysisresultsdatafilename', size=(50, 1), enable_events=True),
                           sg.FileBrowse('Select File', file_types=(('CSV Files', '*.csv'), ('All Files', '*.*'))),
                           sg.Button('Save Subset', size=(10, 1), key='btn_savedotplotsubset')],

                          [sg.InputText('LB28 Modulation Over AWGN Channel', key='in_analysisresultscharttitle', size=(50, 1), enable_events=True)],

                          #[sg.Graph(key='graph_dotplotdata', canvas_size = (1200, 700), graph_bottom_left=(0,0), graph_top_right = (2000, 500), background_color='white', expand_x=False, expand_y=True)],
                          [sg.Graph(key='graph_dotplotdata', canvas_size = (1400, 700), graph_bottom_left=(0,0), graph_top_right = (2000, 500), background_color='white', expand_x=False, expand_y=True)],

                        ], size=(1400, 750), expand_y=True )],

                        ] 


    self.layout_simulator_charts = [

                        [ sg.Frame('Simulations', [

                          [sg.Button('Plot Results', size=(10, 1), key='btn_plot_simulation'),
                           sg.Combo(combo_simulator_chart_options, key='option_simulator_chart_types', default_value=combo_simulator_chart_options[0] ),
                           sg.Text('Hue: ')  ,
                           sg.Slider(range=(0.01,1), default_value = 0.5, orientation='h', resolution=0.01, expand_x = False, enable_events = True, key='slider_wave_hue'),
                           sg.Text('Saturation: ')  ,
                           sg.Slider(range=(0.01,1), default_value = 0.5, orientation='h', resolution=0.01, expand_x = False, enable_events = True, key='slider_wave_saturation')],
                          [sg.Slider(range=(0.001,4), default_value = 0.101, orientation='h', resolution=0.001, expand_x = True, enable_events = True, key='slider_wave_scale')],

                          [sg.Graph(key='graph_simulation1', canvas_size = (1200, 900), graph_bottom_left=(0,0), graph_top_right = (2000, 500), background_color='white', expand_x=False, expand_y=True)],

                        ], size=(1200, 950), expand_y=True )],

                        ] 




    self.layout_about = [
                          [sg.Button('Repository', key='btn_mainarea_visitgithub')],
                          [sg.MLine(about_text, size=(64, 20), font=("Courier New", 9),expand_x = True, expand_y=True, disabled = True)], 
                        ] 




    self.layout_rxtx = [


                        [ sg.Frame('Waterfall', [

                        #[  sg.Text('Indices Lower: -----', size=(170, 1), key='text_indices_lower')],
                        #[  sg.Text('Indices Higher: -----', size=(170, 1), key='text_indices_higher')],

                        [

                        sg.Text('Hue: ')  ,
                        sg.Slider(range=(0.1,1), size=(15, 20), default_value = 0.5, orientation='h', resolution=0.1, expand_x = False, enable_events = True, key='slider_waterfall_hue'),
                        sg.Text('Saturation: ')  ,
                        sg.Slider(range=(0.1,1), size=(15, 20), default_value = 0.5, orientation='h', resolution=0.1, expand_x = False, enable_events = True, key='slider_waterfall_saturation'),
                        sg.Text('Scale: ')  ,
                        sg.Slider(range=(0.1,10), size=(15, 20), default_value = 2, orientation='h', resolution=0.1, expand_x = False, enable_events = True, key='slider_waterfall_scale'),

                        sg.CBox('10Hz Increments', key='cb_frequency_slider_resolution_10hz', enable_events = True, default=False ),

                        sg.CBox('40Hz Increments', key='cb_frequency_slider_resolution', enable_events = True, default=True ),

                        sg.Text('TX', key='text_transmit_status', font=("Courier New", 11), text_color='light green', visible = True)  ,
                        sg.Text('RX', key='text_receive_status', font=("Courier New", 11), text_color='light green', visible = True)  ,
                        sg.Text('DEC', key='text_decode_status', font=("Courier New", 11), text_color='light green', visible = True)  ,


                        sg.Text('FFT Frequency:', visible = False)  ,
                        sg.Text('-----', key='text_info_fftfreq', visible = False),
                        sg.Text('Low Frequency:', visible = False)  ,
                        sg.Text('-----', key='text_info_freq1', visible = False),
                        sg.Text('High Frequency:', visible = False)  ,
                        sg.Text('-----', key='text_info_freq2', visible = False),

                        sg.Text('Mode Info:')  ,
                        sg.Text('-----', key='text_info_description')],





                        [ sg.Frame('Density plot', [

                          [ sg.Text('0           100          200          300          400          500          600           700          800          900        1000         1100        1200        1300        1400        1500        1600         1700       1800         1900        2000        2100         2200        2300         2400        2500        2600        2700        2800        2900     3000' )] ,

                          #[sg.Graph(key='graph_density', canvas_size = (1170, 250), graph_bottom_left=(0,0), graph_top_right = (3000, 100), background_color='white', expand_x=False, expand_y=False)],
                          [sg.Graph(key='graph_density', canvas_size = (1430, 180), graph_bottom_left=(0,0), graph_top_right = (3000, 100), background_color='white', expand_x=False, expand_y=False)],

                        ], size=(1500, 300))],

                        ], size=(1500, 300) )],


                        ] 


    self.layout_I3_test = [

                           [sg.Text('Intra Combine and Extract: '),
                            sg.CBox('Override Combine', key='cb_overridecombine', default=False ),
                            sg.Combo(combo_intra_combine_options, key='combo_intra_combine_type', default_value=combo_intra_combine_options[8], enable_events=True),
                            sg.Combo(combo_intra_extract_options, key='combo_intra_extract_type', default_value=combo_intra_extract_options[4], enable_events=True),
                            sg.InputText('1', key='in_intra_extract_factor', size=(10, 1), enable_events=True)],

                           #[sg.InputText('0.9', key='in_intra_extract_filterratio', size=(10, 1), enable_events=True),
                           # sg.InputText('0.85', key='in_intra_extract_filterinc', size=(10, 1), enable_events=True),
                           [sg.InputText('0.99', key='in_intra_extract_filterratio', size=(10, 1), enable_events=True),
                            sg.InputText('0.99', key='in_intra_extract_filterinc', size=(10, 1), enable_events=True),
                            sg.InputText('2e-3', key='in_intra_extract_searchaccuracy', size=(10, 1), enable_events=True),
                            sg.CBox('Simulate random phase shift offset', key='cb_simulatephaseshift', default=False ),
                            sg.CBox('Additive random phase shift offset', key='cb_simulatephaseshift_add', default=False ),
                            sg.CBox('Subtractive random phase shift offset', key='cb_simulatephaseshift_remove', default=False ),
                            sg.CBox('mid-signal thirds phase delay', key='cb_simulatemidsignalphasedelatthirds', default=False )],
                           [sg.CBox('Override standing wave offsets', key='cb_override_standingwaveoffsets', default=False ),
                            sg.InputText('0.5', key='in_standingwavelocation', size=(10, 1), enable_events=True),
                            sg.Button('Random', size=(10, 1), key='btn_randomstandingwaveoffset'),
                            sg.CBox('Random Pattern', key='cb_randomizepattern', default=False ),
                            sg.Combo(combo_standingwave_pattern_options, key='combo_standingwave_pattern', default_value=combo_standingwave_pattern_options[0], enable_events=True),
                            sg.Text('Mid Signal Phase Shift Amount: '),
                            sg.InputText('3', key='in_midsignalphaseshiftamount', size=(10, 1), enable_events=True)],
                           [sg.CBox('Override Pattern', key='cb_override_standingwavepattern', default=False ),
                            sg.Combo(combo_standingwave_patterns, key='combo_selectstandingwavepattern', default_value=combo_standingwave_patterns[0], enable_events=True),
                            sg.CBox('Override Downconvert Shift', key='cb_overridedownconvertshift', default=False ),
                            sg.InputText('0.5', key='in_downconvertshift', size=(10, 1), enable_events=True),
                            sg.CBox('Override Pulse Train Sigma', key='cb_overridepulsetrainsigma', default=False ),
                            sg.InputText('5.0', key='in_pulsetrainsigma', size=(10, 1), enable_events=True),
                            sg.CBox('Override Block Offsets Sigma', key='cb_overrideblockoffsetssigma', default=False ),
                            sg.InputText('1.25', key='in_blockoffsetssigma', size=(10, 1), enable_events=True)],
                           [sg.CBox('Override Pulse Start Sigma', key='cb_overridepulsestartsigma', default=False ),
                            sg.InputText('7', key='in_pulsestartsigma', size=(10, 1), enable_events=True),
                            sg.CBox('Override Spline Smoothing', key='cb_overridesplinesmoothing', default=False ),
                            sg.InputText('130', key='in_splinesmoothing', size=(10, 1), enable_events=True),
                            sg.CBox('Override Doppler Fourths Sigma', key='cb_overridedopplerfourthssigma', default=False ),
                            sg.InputText('3.0', key='in_dopplerfourthssigma', size=(10, 1), enable_events=True),
                            sg.CBox('Pulse Start Envelope Sigma', key='cb_overridepulsestartenvelopesigma', default=False ),
                            sg.InputText('3.0', key='in_pulsestartenvelopesigma', size=(10, 1), enable_events=True)],
                           [sg.CBox('Override Doppler Curve Fit', key='cb_overridedopplercurvefit', default=False ),
                            sg.Combo(combo_dopplercurvefittypes, key='combo_dopplercurvefittype', default_value=combo_dopplercurvefittypes[0], enable_events=True),
                            sg.InputText('10', key='in_dopplersmoothing', size=(10, 1), enable_events=True),
                            sg.CBox('Override Doppler Compression Calc', key='cb_overridedopplercompressioncalc', default=False ),
                            sg.CBox('Absolute', key='cb_overridedopplercompressionabsolute', default=False ),
                            sg.InputText('3', key='in_dopplercompressionfactor', size=(10, 1), enable_events=True),

                            sg.CBox('Override re-decode', key='cb_override_re_decode', default=False )],


                           [sg.CBox('Override FEC Generator Polynomials', key='cb_overridegeneratorpolynomials', default=False ),
                            sg.InputText('13', key='in_fecgeneratorpolynomialdepth', size=(10, 1), enable_events=True),
                            sg.InputText('0o171', key='in_fecgeneratorpolynomial1', size=(10, 1), enable_events=True),
                            sg.InputText('0o123', key='in_fecgeneratorpolynomial2', size=(10, 1), enable_events=True),
                            sg.CBox('Override FEC Puncture Code', key='cb_override_fec_puncture_code', default=False ),
                            sg.InputText('0,1,1,1', key='in_fec_puncture_code', size=(10, 1), enable_events=True),
                            sg.CBox('Override FDM Separation', key='cb_overridefdmseparation', default=False ),
                            sg.Text('FDM pairing: '),
                            sg.Combo(combo_fdmpairlevel_options, key='combo_fdmpairlevel', default_value=combo_fdmpairlevel_options[0], enable_events=True),
                            sg.InputText('92', key='in_fdmseparation', size=(10, 1), enable_events=True)],

                        [sg.Frame('Amplitude', [

                          [
                           sg.Slider(range=(0.01,1), default_value = 0.7, orientation='h', resolution=0.01, expand_x = True, enable_events = True, key='slider_amplitude')],
 
                        ], size=(1200, 60) )],

                        [sg.Frame('Carrier Separation', [
                          [
                           sg.Slider(range=(1, 500), default_value = 15, orientation='h', resolution=1, expand_x = True, enable_events = True, key='slider_carrier_separation')],
                        ], size=(1200, 60) )],


                          ] 


    self.layout_test = [

                          [sg.Text('Eb/N0 dB: -----', size=(30, 1), key='text_ebn0db_value' ) ,
                           sg.Text('Eb/N0 dB (alt): -----', size=(30, 1), key='text_ebn0db_value_alt' ) ,
                           sg.Text('BER: -----', size=(30, 1), key='text_ber_value')  ,
                           sg.Text('Eb/N0: -----', size=(30, 1), key='text_ebn0_value', visible = False ) ,
                           sg.Text('SNR dB: --------', size=(15, 1), key='text_snr_value' ),
                           sg.Text('SNR dB (alt): --------', size=(20, 1), key='text_snr_value_alt' )],


                        [   sg.Button('Run Test', size=(11, 1), key='btn_testit2'),
                            sg.CBox('Use Prod Modes', key='cb_use_prod_modes', default=False ),
                            sg.Button('Test Routine', size=(11, 1), key='btn_testit'),
                            sg.Combo(combo_test_routines, key='combo_test_routine_options', default_value=combo_test_routines[0], enable_events=True),

                            sg.Text('Start At: ', size=(6, 1))  ,
                            sg.InputText('1', key='in_convergence_engine_start_at', size=(6, 1), enable_events=True),

                            sg.Button('Load Solve Data', size=(14, 1), key='btn_load_solve_data'),
                            sg.InputText('solve_data.txt', key='in_solve_data_filename', size=(20, 1), enable_events=True),

                            sg.Text('Sequential Test Count: '),
                            sg.Text('0', key='text_sequential_test_counter'),
                            sg.Button('Reset Test Counter', size=(16, 1), key='btn_resettestcounter'),

                            #sg.Text('', expand_x = True),
                            sg.Button('Reset Mode', size=(12, 1), key='btn_reset'),
                            sg.Button('Save', size=(8, 1), key='btn_save')],


                       [
                           sg.Combo(combo_modem_modes, key='combo_main_modem_modes', default_value=combo_modem_modes[8], enable_events=True),
                           sg.CBox('Display Phases', key='cb_display_phases', default=True ),
                           sg.Text('Chart Type: '),
                           sg.Combo(combo_chart_options, key='option_chart_options', default_value=combo_chart_options[1] ),
                           sg.Text('Chunk Size: ')  ,
                           sg.Combo(combo_chunk_options, key='combo_chunk_options', default_value=combo_chunk_options[5], enable_events=True),
                           sg.CBox('Align 1st Carrier', key='cb_enable_align', default=True ),
                           sg.Combo(combo_align_options, key='option_carrier_alignment', default_value=combo_align_options[10] ),

                           sg.CBox('Override Padding Character', key='cb_override_padding_character', default=False ),
                           sg.InputText('a', key='in_padding_character', size=(5, 1), enable_events=True),

                           sg.CBox('Override LDPC SNR', key='cb_override_ldpc_snr', default=False ),
                           sg.InputText('5', key='in_ldpc_snr', size=(5, 1), enable_events=True),

                           sg.CBox('Tx De-Tune', key='cb_enable_tx_detune', default=False ),
                           sg.InputText('1.0015', key='in_tx_detune_ratio', size=(5, 1), enable_events=True),
                           sg.InputText('0.0', key='in_tx_detune_fs', size=(5, 1), enable_events=True)],


                          [sg.CBox('Override Sample Rate', key='cb_enable_sample_rate_override', default=False),
                           sg.InputText('', key='in_sample_rate_override', size=(8, 1), enable_events=True),
                           sg.CBox('Override Block Size: ', key='cb_override_blocksize', default=False ),
                           sg.InputText('51200', key='in_symbol_block_size', size=(8, 1), enable_events=True),
                           sg.CBox('48kHz sampling', key='cb_override_standard48k', default=False, enable_events=True ),
                           sg.CBox('16kHz sampling', key='cb_override_sampling16k', default=False, enable_events=True ),
                           sg.CBox('RX Frequency Delta', key='cb_enable_rxfrequencydelta', default=False, enable_events=True ),
                           sg.InputText('-1.05', key='in_rxfrequencydelta', size=(8, 1), enable_events=True),
                           sg.CBox('Random Message', key='cb_override_random_message', default=False, enable_events=True ),
                           sg.CBox('Bypass Display', key='cb_bypass_display_during_test', default=False, enable_events=True ),
                           sg.CBox('Override txrx filter width', key='cb_override_txrx_filter_width', default=False, enable_events=True ),
                           sg.InputText('-190', key='in_txrx_filter_width', size=(8, 1), enable_events=True),
                           sg.InputText('-190', key='in_txrx_filter_width_2', size=(8, 1), enable_events=True)],


                          [
                           #sg.Combo(combo_modem_modes, key='combo_main_modem_modes', default_value=combo_modem_modes[8], enable_events=True),
                           #sg.Button('CW encoder', size=(11, 1), key='btn_cw_start', visible = False),
                           #sg.Button('init output stream', size=(11, 1), key='btn_init_ostream', visible = False),
                           #sg.Button('START', size=(5, 1), key='btn_init_test', visible = False),
                           #sg.Button('STOP', size=(5, 1), key='btn_stop8pskdecoder', visible = False),
                           #sg.Button('draw plot', size=(11, 1), key='btn_canvasdrawplotwaveform', visible = False),
                           #sg.Button('start 8psk decoder', size=(11, 1), key='btn_8pskdecoder', visible = False),
                           sg.CBox('Enable AWGN', key='cb_enable_awgn', default=True ),
                           sg.CBox('Enable Timing Noise', key='cb_enable_timing_noise', default=False ),
                           sg.CBox('Enable Phase Noise', key='cb_enable_phase_noise', default=False ),

                           sg.CBox('Override Doppler', key='cb_override_doppler_params', default=False ),
                           sg.Text('Delta: ')  ,
                           sg.InputText('0.5', key='in_doppler_delta', size=(4, 1), enable_events=True),
                           sg.Text('Num DP: ')  ,
                           sg.InputText('10', key='in_doppler_numdp', size=(4, 1), enable_events=True),
                           sg.Text('CZT: ')  ,
                           sg.InputText('4000', key='in_doppler_czt', size=(4, 1), enable_events=True),
                           sg.Text('Padding: ')  ,
                           sg.InputText('1', key='in_doppler_padding', size=(4, 1), enable_events=True),
                           sg.Text('HiRes Upconvert: ')  ,
                           sg.InputText('10', key='in_doppler_hires_upconvert', size=(4, 1), enable_events=True),
                           sg.Text('Upconvert: ')  ,
                           sg.InputText('1', key='in_doppler_upconvert', size=(4, 1), enable_events=True),

                           sg.CBox('Override dws & skew', key='cb_override_dws_skew', default=False ),
                           sg.InputText('1.0,0.0', key='in_dws_skew', size=(8, 1), enable_events=True),

                           sg.CBox('Calc LDS Params', key='cb_calc_lds_params', default=False )],
 

                           #sg.Text('Block Size: ')  ,
                           #sg.Combo(combo_separation_options, key='option_separation_options', default_value=combo_separation_options[2] ),
                          #[sg.Text('Chunk Size: ')  ,
                          # sg.Combo(combo_chunk_options, key='combo_chunk_options', default_value=combo_chunk_options[5], enable_events=True)],
                          [sg.CBox('Override RRC Alpha: ', key='cb_override_rrc_alpha', default=False ),
                           sg.InputText('0.7', key='in_rrc_alpha', size=(8, 1), enable_events=True),
                           sg.CBox('Override RRC T: ', key='cb_override_rrc_t', default=False ),
                           sg.InputText('0.9', key='in_rrc_t', size=(8, 1), enable_events=True),
                           sg.CBox('Override carrier separation', key='cb_enable_separation_override', default=True ),
                           sg.CBox('Override Extraction Threshold', key='cb_override_extractionthreshold', default=False ),
                           sg.InputText('600', key='in_extractionthreshold', size=(8, 1), enable_events=True),

                           sg.CBox('Override FFT Filter', key='cb_override_fft_filter', default=False ),
                           sg.InputText('-3,2,-2,3', key='in_fft_filter', size=(20, 1), enable_events=True),

                           sg.CBox('Override FFT Interpolate', key='cb_override_fft_interpolate', default=False ),
                           sg.InputText('-3,2,-2,3', key='in_fft_interpolate', size=(20, 1), enable_events=True)],

                          [sg.CBox('Override Costas Loop', key='cb_override_costasloop', default=False, enable_events=True ),
                           sg.InputText('', key='in_costasloop_dampingfactor', size=(6, 1), enable_events=True),
                           sg.InputText('', key='in_costasloop_loopbandwidth', size=(6, 1), enable_events=True),
                           sg.InputText('', key='in_costasloop_K1', size=(6, 1), enable_events=True),
                           sg.InputText('', key='in_costasloop_K2', size=(6, 1), enable_events=True),
                           sg.CBox('Override Downconvert Method', key='cb_override_downconvertmethod', default=False ),
                           sg.Combo(combo_downconvert_options, key='combo_downconvert_type', default_value=combo_downconvert_options[1], enable_events=True),
                           sg.Text('Text Options: ')  ,
                           sg.Combo(combo_text_options, key='combo_text_options', default_value=combo_text_options[3], enable_events=True),

                           sg.Text('Code Options: ')  ,
                           sg.Combo(combo_code_options, key='combo_code_options', default_value=combo_code_options[0], enable_events=True),
                           sg.Text('CRC fragment size: ')  ,
                           sg.InputText('16', key='in_crc_fragment_size', size=(8, 1), enable_events=True, disabled = False),
                           sg.CBox('Show CZT frequencies', key='cb_test_show_czt_frequencies', default=False, enable_events=True )],


                        [sg.Frame('Generate Test Data', [

                          [
                           sg.Combo(combo_random_choice_options, key='option_random_choices', default_value=combo_random_choice_options[0] ),

                           sg.CBox('Use Audio Sample', key='cb_test_routine_use_audio_sample', default=False, enable_events=True ),
                           sg.Combo(combo_audio_sample_options, key='combo_audio_sample_name', default_value=combo_audio_sample_options[0], enable_events=True),

                           sg.Text('Random Values + \\ - : '),
                           sg.InputText('0.2', key='in_random_plus_minus', size=(8, 1), enable_events=True),
                           sg.Text('Increments: '),
                           sg.InputText('1000', key='in_random_increments', size=(8, 1), enable_events=True),
                           sg.Text('Num Cycles: '),
                           sg.InputText('5000', key='in_random_numcycles', size=(8, 1), enable_events=True),
                           sg.Button('Generate', size=(8, 1), key='btn_generate_test_data'),
                           sg.InputText('osmod_v0-1-0_results_data.csv', key='in_resultsdatafilename', size=(30, 1), enable_events=True),
                           sg.FileBrowse('Select File', file_types=(('CSV Files', '*.csv'), ('All Files', '*.*')))],
 
                        ], size=(1400, 50) )],


                        [sg.Frame('AWGN Factor', [

                          [
                           sg.Slider(range=(0,100), default_value = 8, orientation='h', resolution=0.01, expand_x = True, enable_events = True, key='btn_slider_awgn')],
 
                        ], size=(1400, 60) )],







                        #[sg.Frame('Chart 1', [
                        #  [sg.Canvas(key='chart_canvas_oneoffour', size=(100, 50), expand_x=False, expand_y=False)],
                        #], size=(500, 250) ),
                        # sg.Frame('Chart 2', [
                        #  [sg.Canvas(key='chart_canvas_twooffour', size=(11, 100), expand_x=False, expand_y=False)],
                        #], size=(500, 250) )],




                        ] 



    self.layout_test_main = [
                          #[sg.Button('test', key='btn_testmain')],
                          #[sg.MLine(about_text, size=(64, 20), font=("Courier New", 9),expand_x = True, expand_y=True, disabled = True)], 



                       [sg.Frame('Main Window Frame', [


                       [
                        #sg.Button('Reset All Modes', size=(8, 1), key='btn_reset_all'),


                       sg.Frame('Aperture Hz +/-', [
                           [sg.Slider(range=(0.1, 10), default_value = 5.0, orientation='h', resolution=0.1, expand_x = False, expand_y = True, enable_events = True, disabled = False, key='slider_fft_aperture')],

                        ], size=(120, 60), visible = True),


                        sg.Frame('Rx - Linear Doppler Shift', [
                           #[sg.Slider(range=(0.5, 2), default_value = 1, orientation='h', resolution=0.000001, expand_x = False, expand_y = True, enable_events = True, key='slider_resample_fine_tune'),
                           [sg.Slider(range=(0.5, 2), size=(10, 20), default_value = 1, orientation='h', resolution=0.0001, expand_x = False, expand_y = True, enable_events = True, key='slider_resample_fine_tune'),
                            sg.CBox('Lock', key='cb_enable_fine_tune_resample', default=False, enable_events=True ),
                            sg.CBox('Auto Correct', key='cb_enable_resample_auto_correct', default=False, enable_events=True, disabled=True, visible = False )],

                        ], size=(150, 60)),

                        sg.Frame('Rx - Frequency Shift', [
                           [sg.Slider(range=(-4, 4), size=(10, 20), default_value = 0, orientation='h', resolution=0.01, expand_x = False, expand_y = True, enable_events = True, key='slider_freq_fine_tune'),
                            sg.CBox('Lock', key='cb_enable_fine_tune_frequency', default=False, enable_events=True ),
                            sg.CBox('Auto Correct', key='cb_enable_frequency_shift_auto_correct', default=False, enable_events=True, disabled=True, visible = False )],

                        ], size=(150, 60)),


                        sg.Frame('Auto Correct', [
                           [sg.CBox('LDS & FS', key='cb_enable_block_level_resample_auto_correct', default=False, enable_events=True, disabled=False ),
                            sg.Combo(combo_lds_converge_options, key='combo_lds_converge_options', size=(8, 1), font=("Helvetica", 10), default_value=combo_lds_converge_options[6], enable_events=True, visible=True),
                            sg.CBox('FS Only', key='cb_enable_auto_correct_frequency_only', default=False, enable_events=True, disabled=False, visible = False )],

                           [sg.CBox('Converge', key='cb_enable_auto_correct_alternative', default=True, enable_events=True ),

                            sg.CBox('All', key='cb_enable_lds_crc_solve_all', default=True, enable_events=True, visible = False )],


                        ], size=(160, 60)),


                        #sg.Frame('Decode', [
                        #   [sg.Button('Retry', size=(6, 1), font=("Helvetica", 10), key='btn_re_decode', visible=True)],
                        #   [sg.CBox('All', key='cb_enable_lds_crc_solve_all', default=True, enable_events=True )],
                        #], size=(80, 60), visible=True),


                        sg.Frame('Deviation', [
                           [sg.Text('LDS: ', size=(25, 1), font=("Helvetica", 12), key='text_decode_accuracy_metric' )] ,
                           [sg.Text('FS: ', size=(25, 1), font=("Helvetica", 12), key='text_decode_accuracy_metric_2' )] ,

                        ], size=(200, 60), visible=False),

                        sg.Frame('Correction', [
                           [sg.Text('LDS: ', size=(25, 1), font=("Helvetica", 12), key='text_decode_lds_correction_hz' )] ,
                           [sg.Text('FS: ', size=(25, 1), font=("Helvetica", 12), key='text_decode_fs_correction_hz' )] ,

                        ], size=(110, 60)),

                        #sg.Frame('Manual Selector', [
                        sg.Frame('Signal Search / Detect', [
                           [sg.Combo(combo_searchspan_selector, key='combo_searchspan_selector', size=(15, 1), font=("Helvetica", 10), default_value=combo_searchspan_selector[0], enable_events=True, visible=True)],

                           [sg.CBox('Signal Detect', key='cb_enable_automatic_mode_detection', default=False ),

                            sg.Combo(combo_re_decode_selector, key='combo_re_decode_selector', size=(4, 1), font=("Helvetica", 10), default_value=combo_re_decode_selector[0], enable_events=True, visible=False)],

                        ], size=(120, 60)),

                        sg.Frame('Detect Sensitivity', [
                           [sg.Slider(range=(0.1, 100), size=(10, 20), default_value = 10, orientation='h', resolution=0.1, expand_x = False, expand_y = True, enable_events = True, key='slider_signal_detect_sensitivity')],

                        ], size=(90, 60)),



                        sg.Frame('Frequency Bias', [
                           [sg.Slider(range=(0.5, 2), default_value = 1.14, orientation='h', resolution=0.01, expand_x = False, expand_y = True, enable_events = True, key='slider_low_freq_bias_filter')],

                        ], size=(120, 60), visible=False),


                        sg.Text('', expand_x = True),
                        sg.Button('Exit', size=(8, 1))],





                          [ sg.Frame('Beacon Timer', [
                           [
                            sg.CBox('Beacon', key='cb_enable_beacon_mode', font=("Helvetica", 12), default=False, enable_events=True ),
                            sg.CBox('Randomized', key='cb_enable_beacon_seq_randomized', font=("Helvetica", 12), default=False, enable_events=True )],

                           [
                            sg.Combo(combo_beacon_one_in_n, key='option_beacon_one_in_n', default_value=combo_beacon_one_in_n[0], enable_events=True, visible = False ),
                            sg.Combo(combo_beacon_timer_interval, key='combo_settings_beacon_timer_interval', default_value=combo_beacon_timer_interval[0], enable_events=True ),
                            sg.Combo(combo_beacon_type, default_value=combo_beacon_type[0], key='option_beacon_type', size=(17, 1))],

                           ], size=(240, 70) ),


                            sg.Frame('Time Sync Messages', [
                               [sg.CBox('QSO', key='cb_enable_sync_rx_processing_timing', font=("Helvetica", 12), default=False, enable_events=True ),
                                sg.Combo(combo_syncmsg_timer_interval, default_value=combo_syncmsg_timer_interval[0], key='option_syncmsg_timer_interval', size=(17, 1), enable_events=True)],

                               [sg.CBox('Multi Frame', key='cb_enable_multi_section_message', font=("Helvetica", 12), default=False, enable_events=True, disabled = True ),

                                sg.CBox('Net', key='cb_enable_osmod_net', font=("Helvetica", 12), default=False, enable_events=True, disabled = True )],

                                #sg.Slider(range=(-1, 1),size=(15, 25),  default_value = 0, orientation='h', resolution=0.1, expand_x = False, expand_y = False, enable_events = True, key='slider_listen_process_cycle')],
                                #sg.Button('Send', size=(8, 1), key='btn_send_sync_message')],

                                #sg.Combo(combo_timing_choices, key='combo_select_timing_choice', size=(80, 1), font=("Helvetica", 12), default_value=combo_timing_choices[1], enable_events=True)],

                           ], size=(180, 70)),

                           #sg.Frame('Net', [
                           #[sg.CBox('Enable', key='cb_enable_osmod_net', font=("Helvetica", 12), default=False, enable_events=True )],
                           #], size=(80, 70)),


                           sg.Frame('Freestyle - Squelch', [
                               [sg.CBox('QSO', key='cb_enable_squelch_rx_processing', font=("Helvetica", 12), default=True, enable_events=True ),
                                sg.Slider(range=(0, 20),size=(20, 25),  default_value = 1.0, orientation='h', resolution=0.01, expand_x = False, expand_y = False, enable_events = True, key='slider_signal_squelch')],

                           ], size=(180, 70)),

                           sg.Frame('Squelch Reset', [
                              [sg.Slider(range=(0, 20),size=(20, 25),  default_value = 1.0, orientation='h', resolution=0.01, expand_x = False, expand_y = False, enable_events = True, key='slider_signal_squelch_reset')],

                           ], size=(110, 70)),

                            sg.Frame('Detected Mode', [
                            [sg.Text(' -----', size=(19, 1), font=("Helvetica", 12), key='text_input_detected_mode' )],
                            [sg.Text(' -----', size=(19, 1), font=("Helvetica", 12), key='text_input_detected_block_start' )],

                            ], size=(150, 70)),

                            sg.Frame('CRC Filter', [
                                [sg.CBox('Enable', key='cb_enable_crc_filter', default=False, enable_events = True )],

                                [sg.Combo(combo_crc_filter_types, key='combo_crc_filter_types', size=(10, 1), font=("Helvetica", 10), default_value=combo_crc_filter_types[2], enable_events=True, visible=True)],

                            ], size=(110, 60))],


                           #sg.Text('Output Gain:', font=("Helvetica", 12), expand_x = False),
                           #sg.CBox('hi-fi', key='cb_enable_hifi_output_sampling', font=("Helvetica", 12), default=True, enable_events=True ),
                           #sg.Slider(range=(0, 1),size=(20, 25),  default_value = 1, orientation='h', resolution=0.01, expand_x = False, expand_y = False, enable_events = True, key='slider_signal_outgain')],
                           #], size=(240, 60))],

                           [sg.Table(values='', headings=['Frequency', 'Mode', 'Timestamp', 'Message'],
                            max_col_width=150,
                            col_widths=[7, 18, 14, 100],
                            auto_size_columns=False,
                            justification='left',
                            enable_events=True,
                            expand_x = True,
                            expand_y = True,
                            font=("Helvetica", 12),
                            select_mode=sg.TABLE_SELECT_MODE_EXTENDED,
                            num_rows=6, key='tbl_frequency_mode_message')],

                           #sg.MLine("some text goes in here", size=(150, 5), font=("Courier New", 9),expand_x = False, expand_y=True, disabled = True), 
                           #sg.MLine("some more text goes in here", size=(50, 5), font=("Courier New", 9),expand_x = False, expand_y=True, disabled = True)], 







                        [
                            sg.Text('Queue: ', size=(6, 1), font=("Helvetica", 12)),
                            sg.Text('', size=(140, 1), font=("Helvetica", 12), key='text_multi_frame_remainder' )],


                        [
                            sg.MLine('', size=(120, 2), font=("Courier New Bold", 11), key='ml_txrx_sendtext', text_color='black', background_color='white', expand_y=False, disabled = False, enable_events = True), 

                            sg.CBox('EOM Callsign', key='cb_enable_eom_callsign', default=False ),

                            sg.CBox('Queue', key='cb_time_sync_queue_msg', default=False , visible=True, enable_events = True, disabled = True)],



                            #sg.InputText('', key='ml_txrx_sendtext', size=(150, 1), font=("Courier New", 9), text_color='black', background_color='white', enable_events=True),

                            #sg.Button('Queue / Send', size=(11, 1), key='btn_another_button', visible=True)],
                            #sg.Button('Tx Send', size=(15, 1), key='btn_init_test', visible=True),
                            #sg.CBox('EOM Callsign', key='cb_enable_eom_callsign', default=False ),


                          [
                           sg.Button('Rx - Listen', size=(11, 1), key='btn_8pskdecoder', visible=True),
                           sg.CBox('Continuous', key='cb_continuous_decode', default=True , visible=False, enable_events = True),
                           sg.Button('Stop Rx', size=(11, 1), key='btn_stop8pskdecoder', visible=False),
                           #sg.Button('init output stream', size=(18, 1), key='btn_init_ostream'),
                           #sg.Button('draw plot', size=(11, 1), key='btn_canvasdrawplotwaveform'),
                           #sg.Button('Tx / Rx', size=(11, 1), key='btn_txrx', visible=False),
                           sg.Button('TxRx 1', size=(6, 1), key='btn_txrx_c_code', visible=False),
                           sg.Button('Tx / Rx', size=(8, 1), key='btn_txrx_c_code_2', visible=False),

                           sg.Button('Tx - Send', size=(11, 1), key='btn_init_test', visible=True),
                           sg.CBox('TX + RX', key='cb_send_tx_plus_rx', default=True, visible = True ),


                           sg.CBox('Truncate - Pad', key='cb_truncate_to_max_msglength', default=True, visible = False ),

                           sg.Text('Msg Length: ', size=(13, 1), visible = True ) ,
                           sg.Combo(combo_modem_message_lengths, key='combo_max_message_length', size=(4, 1), font=("Helvetica", 10), default_value=combo_modem_message_lengths[2], enable_events=True, disabled=False, visible = True),

                           sg.CBox('CRC', key='cb_enable_crc', default=False, enable_events=True ),

                           sg.CBox('Extrapolate', key='cb_override_extrapolate', default=False ),

                           sg.Text('                           '),

                           sg.Button('Cancel', size=(11, 1), key='btn_stop_tx', visible=True),

                           sg.Text('          '),

                           sg.Button('Re-Decode', size=(9, 1), font=("Helvetica", 10), key='btn_re_decode', visible=True),


                           sg.Text('', expand_x = True),

                           sg.CBox('Preset', key='cb_use_preset_message', default=True ),


                           #sg.Button('TEST', size=(5, 1), key='btn_testit'),
                           sg.CBox('Save Sampled Signal', key='cb_savesampledsignal', default=False, visible=False )],
                           #sg.InputText('sampled.wav', key='in_sampledsignalname', size=(15, 1)),
                           #sg.Button('Load and Process', size=(15, 1), key='btn_loadandprocesssampledsignal')],


                        [
                            sg.MLine('', size=(64, 8), font=("Courier New Bold", 12), key='ml_txrx_recvtext', text_color='black', background_color='white', expand_x = True, expand_y=False, disabled = True)], 


                        [sg.Frame('Modulation', [
                          [sg.Combo(combo_modem_prod_modes, key='combo_main_modem_prod_modes', size=(80, 1), font=("Helvetica", 12), default_value=combo_modem_prod_modes[36], enable_events=True)],

                        ], size=(200, 60)),


                         sg.Frame('Frequency', [
                          [
                           sg.Slider(range=(240,2960), default_value = 1400, orientation='h', resolution=1, expand_x = True, enable_events = True, key='slider_frequency')],
                           #sg.Slider(range=(0,3050), default_value = 1480, orientation='h', resolution=37, expand_x = True, enable_events = True, key='slider_frequency')],
                        ], size=(400, 60) ),

                       
                          


                           #sg.Text('Squelch:', font=("Helvetica", 12), expand_x = False),
                           #sg.Slider(range=(0, 10),size=(20, 25),  default_value = 0.0, orientation='h', resolution=0.01, expand_x = False, expand_y = False, enable_events = True, key='slider_signal_squelch'),

                           sg.Frame('Signal - Magnitude & SNR', [
                              [sg.Text('Magnitude: -----', size=(15, 1), key='text_input_signal_magnitude_passband' )],

                              [sg.Text('SNR dB (est.): --------', size=(18, 1), key='text_snr_value_new' )],

                              #[sg.Text('Avg -----', size=(6, 1), font=("Helvetica", 12), key='text_input_signal_magnitude_passband_smoothed' )],

                           ], size=(140, 60)),


                           #sg.Text('Passband Magnitude: ', size=(16, 1), font=("Helvetica", 12) ) ,
                           #sg.Text('-----', size=(6, 1), font=("Helvetica", 12), key='text_input_signal_magnitude_passband' ) ,

                           sg.Frame('Input Gain', [
                              #[sg.Text('-----', size=(6, 1), font=("Helvetica", 12), key='text_input_signal_magnitude_passband' )],
                              [sg.CBox('hi-fi', key='cb_enable_hifi_input_sampling', font=("Helvetica", 12), default=False, enable_events=True, visible=False ),
                               sg.Slider(range=(0, 10),size=(20, 25),  default_value = 1, orientation='h', resolution=0.01, expand_x = False, expand_y = False, enable_events = True, key='slider_signal_ingain')],

                           ], size=(140, 60)),

                           #sg.Text('Input Gain:', font=("Helvetica", 12), expand_x = False),
                           #sg.CBox('hi-fi', key='cb_enable_hifi_input_sampling', font=("Helvetica", 12), default=True, enable_events=True ),
                           #sg.Slider(range=(0, 10),size=(20, 25),  default_value = 1, orientation='h', resolution=0.01, expand_x = False, expand_y = False, enable_events = True, key='slider_signal_ingain'),


                           sg.Frame('Output Gain', [
                              [sg.CBox('hi-fi', key='cb_enable_hifi_output_sampling', font=("Helvetica", 12), default=False, enable_events=True, visible=False ),
                               sg.Slider(range=(0, 10),size=(20, 25),  default_value = 0.1, orientation='h', resolution=0.01, expand_x = False, expand_y = False, enable_events = True, key='slider_signal_outgain')],

                           ], size=(140, 60)),

                           sg.Frame('Mode Type', [
                              [sg.CBox('FEC', key='cb_enable_decode as FEC', font=("Helvetica", 12), default=False, enable_events=True, visible=True ),
                               sg.Button('Decode Again', size=(11, 1), key='btn_idecode_again_for_fec', visible=True)],

                           ], size=(160, 60), visible=False)],





                        ], size=(1100, 580))],




                        ] 

    self.layout_test_main2 = [
                          [sg.Button('Repository', key='btn_mainarea_visitgithub_123')],
                          [sg.MLine(about_text, size=(64, 20), font=("Courier New", 9),expand_x = True, expand_y=True, disabled = True)], 
                        ] 

    self.layout_settings = [
                           [sg.Frame('Callsign & Group', [
                              [sg.Text('Callsign: ', size=(9, 1) ) ,
                               sg.InputText('', key='in_station_callsign', size=(24, 1), enable_events=True)],
                              [sg.Text('Group: ', size=(9, 1) ) ,
                               sg.InputText('', key='in_group', size=(24, 1), enable_events=True)],
                              [sg.Text('Locator: ', size=(9, 1) ) ,
                               sg.InputText('', key='in_locator_grid_square', size=(24, 1), enable_events=True)],

                              #[sg.Text('-----', size=(8, 1), font=("Helvetica", 20), text_color='light green', key='text_utc_clock' )],

                           ], size=(350, 110))],

                           [sg.Button('Save Modem Settings', size=(20, 1), key='btn_save_modem_settings')],


                           [sg.Frame('IO Devices', [

                          [sg.Text('Input: ', size=(9, 1) ) ,
                           sg.Combo(combo_modem_devices, key='combo_main_modem_input_device', size=(30, 1), font=("Helvetica", 10), default_value=combo_modem_devices[default_input_device_index], enable_events=True)],
                         [sg.Text('Output: ', size=(9, 1) ) ,
                           sg.Combo(combo_modem_devices, key='combo_main_modem_output_device', size=(30, 1), font=("Helvetica", 10), default_value=combo_modem_devices[default_output_device_index], enable_events=True)],
                           ], size=(350, 70))],



                           [sg.Frame('Options', [

                          [sg.Text('Extrapolate: ', size=(9, 1) ) ,
                           sg.Combo(combo_extrapolate, key='combo_extrapolate_option', size=(30, 1), font=("Helvetica", 10), default_value=combo_extrapolate[0], enable_events=True)],

                          [sg.CBox('Enable Combination Decodes', key='cb_enable_combination_decodes', font=("Helvetica", 12), default=True, enable_events=True, visible=True )],

                          [sg.Text('Max Combinations: ', size=(14, 1) ) ,
                           sg.InputText('10', key='in_decode_max_combinations', size=(24, 1), enable_events=True)],

                          #[sg.Text('Tx: ', size=(9, 1) ) ,
                          # sg.Combo(combo_txrx_choices, key='combo_txrx_option', size=(30, 1), font=("Helvetica", 10), default_value=combo_txrx_choices[0], enable_events=True)],
                           ], size=(350, 100))],




                           [sg.Frame('Net Settings', [
                              [sg.Text('Input: ', size=(5, 1) )] ,

                              #[sg.Text('-----', size=(8, 1), font=("Helvetica", 20), text_color='light green', key='text_utc_clock' )],

                           ], size=(100, 60), visible=False)],


                          #[sg.Button('Repository', key='btn_mainarea_visitgithub_123')],
                          #[sg.MLine(about_text, size=(64, 20), font=("Courier New", 9),expand_x = True, expand_y=True, disabled = True)], 
                        ] 


    self.tabgrp = [

                           [sg.Frame('Clock & Timers', [


                           [sg.Frame('UTC', [
                              [sg.Text('-----', size=(8, 1), font=("Helvetica", 20), text_color='light green', key='text_utc_clock' )],

                           ], size=(100, 60)),

                           sg.Frame('Countdown Timer', [
                            [sg.Text('----', size=(9, 1), font=("Helvetica", 18), key='beacon_clock', justification = 'center')],
                           ], size=(100, 60)),

                            sg.Frame('Net Live', [
                            [sg.Text('', size=(9, 1), font=("Helvetica", 18), key='text_net_on_air', justification = 'center')],

                           ], size=(100, 60))],


                            [sg.Table(values='', headings=['Callsign', 'Locator', 'Timestamp'],
                            max_col_width=150,
                            col_widths=[12, 12, 14],
                            auto_size_columns=False,
                            justification='left',
                            enable_events=True,
                            expand_x = True,
                            expand_y = True,
                            font=("Helvetica", 12),
                            select_mode=sg.TABLE_SELECT_MODE_EXTENDED,
                            num_rows=6, key='tbl_callsign_locator', size=(400,500))],

                           ], size=(340, 580)),


                            sg.TabGroup([[
                            sg.Tab('OSMOD HF Messenger', self.layout_test_main, title_color='Blue', key='tab_main_phase_charts'),
                            sg.Tab('OSMOD HF Net', self.osmod.osmod_net_layout, title_color='Blue', key='tab_main_phase_charts2', disabled=True),
                            sg.Tab('Settings', self.layout_settings, title_color='Blue', key='tab_main_settings')]],
                            tab_location='centertop',
                            selected_title_color='Black', expand_x = True, expand_y = True, selected_background_color='White', key='tabgrp_livemodem_tabs' )],


                            [sg.TabGroup([[
                             sg.Tab('T\nX\nR\nX', self.layout_rxtx, title_color='Blue', font=("Courier New", 9), border_width =10 ),
                             sg.Tab('T\nS\nT\n1', self.layout_test, title_color='Blue', font=("Courier New", 9), border_width =10, visible = self.osmod.getTestModeEnabled() ),
                             sg.Tab('T\nS\nT\n2', self.layout_I3_test, title_color='Blue', font=("Courier New", 9), border_width =10, visible = self.osmod.getTestModeEnabled() )]],
                             #sg.Tab('Audio TxRx', self.layout_rxtx, title_color='Blue',border_width =10, background_color='Gray' )]],
                       #tab_location='centertop',
                       tab_location='right',
                       size=(1500, 330), selected_title_color='Black', selected_background_color='White', key='tabgrp_main' )]]  






    self.layout_main_charts_tab = [

                              [sg.TabGroup([[
                               #sg.Tab('Testing', self.layout_test_main, title_color='Blue',border_width =10, key='tab_main' ),
                               sg.Tab('Phase Charts', self.layout_phase_charts, title_color='Blue',border_width =10, background_color='Gray' ),
                               sg.Tab('Wave Charts', self.layout_wave_charts, title_color='Blue',border_width =10, background_color='Gray' ),
                               sg.Tab('Pulse Train Charts', self.layout_pulsetrain_charts, title_color='Blue',border_width =10, background_color='Gray' ),
                               sg.Tab('Analysis Charts', self.layout_analysis_charts, title_color='Blue',border_width =10, background_color='Gray' ),
                               sg.Tab('Simulations', self.layout_simulator_charts, title_color='Blue',border_width =10, background_color='Gray' )]],
                               #sg.Tab('testing', self.layout_test_main, title_color='Blue', key='tab_main_phase_charts')]],

                               tab_location='centertop',
                               selected_title_color='Black', selected_background_color='White', key='tabgrp_main_tabs_charts' )],
                            ]


    self.layout_main_tabs = [

                              [sg.TabGroup([[
                               sg.Tab('M\nO\nD\nE\nM', self.tabgrp, title_color='Blue', font=("Courier New", 9), border_width =10, key='tab_main' ),
                               #sg.Tab('OSMOD HF Net', self.createOsmodNetWindow(), title_color='Blue',border_width =10, key='tab_osmod_net' ),
                               #sg.Tab('OSMOD HF Net', self.osmod.osmod_net_layout, title_color='Blue',border_width =10, key='tab_osmod_net' ),

                               sg.Tab('A\nN\nA\nL\nY\nT\nI\nC\nS', self.layout_main_charts_tab, title_color='Blue', font=("Courier New", 9), key='tab_graphsandanalytics', visible = self.osmod.getTestModeEnabled()),
                               sg.Tab('A\nB\nO\nU\nT', self.layout_about, title_color='Blue', font=("Courier New", 9), border_width =10, background_color='Gray' )]],

                               #tab_location='centertop',
                               tab_location='right',
                               selected_title_color='Black', selected_background_color='White', key='tabgrp_main_tabs' )],
                            ]


    self.window = sg.Window("OSMOD de WH6GGO v0.4.5 Alpha - Live Modem + Test and Reference Code for LB28 Modulation", self.layout_main_tabs, default_element_size=(40, 1), grab_anywhere=False, disable_close=True,  size=(1500, 930))                       

    self.osmod.osmod_net.window = self.window
    self.osmod.osmod_net_view.window = self.window
    self.osmod.osmod_net_dispatcher.window = self.window
    self.osmod.osmod_net.parser.window = self.window

    return (self.window)

  def runReceive(self, window, dispatcher):
    self.form_events = dispatcher
    try:
      while True:
        event, values = self.window.read(timeout=100)
       
        try:
          dispatcher.dispatch[event](self.form_events, window, values, self)
        except:
          try: 
            self.osmod.osmod_net_dispatcher.dispatch[event](self.osmod.osmod_net_dispatcher, values)
            sys.stdout.write("Sent event to OSMOD Net\n")
          except:
            #sys.stdout.write("Exception in runReceive: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")
            dispatcher.event_catchall(window, values, self)
            #self.osmod.osmod_net_dispatcher.event_catchall(values)

        if event in ('Exit', None):
          break

      dispatcher.event_exit_receive(values)
      self.window.close()
    except:
      sys.stdout.write("Exception in runReceive: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")
      self.window.close()


class ReceiveControlsProc(object):

  window_initialized = False
  chart_timer = 0

  waterfall_hue = 0.5
  waterfall_saturation = 0.5
  waterfall_scale = 2
  beacon_trigger_time = None
  sync_trigger_time = None
  net_start_time = None
  beacon_trigger_counter = 0
  beacon_modulo = 5
  seq_randomized = 0

  def __init__(self):  
    self.debug = db.Debug(cn.DEBUG_INFO)

    self.colors, self.num_colors = self.createColors()

    return

  def event_catchall(self, window, values, form_gui):

    def drawBackground():
      low_signal_color = self.colors[0] # 'blue'
      if (self.chart_timer) == 0:
        for y in range(0,101):
          window['graph_density'].draw_line(point_from=(0,y), point_to=(3000,y), width=4, color=low_signal_color)
      else:
        window['graph_density'].draw_line(point_from=(0,0), point_to=(3000,0), width=4, color=low_signal_color)


    def updateClock(nowTimeUtc):
      mytime = nowTimeUtc.strftime("%H:%M:%S")
      form_gui.window['text_utc_clock'].update(mytime)

    def updateCountdownTimer(nowTimeUtc):
      if self.beacon_trigger_time != None:
        delta = self.beacon_trigger_time - nowTimeUtc
        triggered, hours = displayDeltaTime(delta)
        if triggered:

          try:
            if form_gui.window['cb_enable_beacon_seq_randomized'].get():
              if self.beacon_trigger_counter % self.beacon_modulo == 0:
                self.seq_randomized = random.randint(0, self.beacon_modulo - 1) 
            else:
              self.seq_randomized = 0

            if self.beacon_trigger_counter % self.beacon_modulo == self.seq_randomized:
              self.beacon_trigger_time = self.getNextTimeIncrementBeacon(window, values, form_gui)

              form_gui.osmod.send_TX_TXRX_Beacon(window, values, form_gui)

            else:
              kernel_action = ocn.KERNEL_RX_BEACON
              form_gui.osmod.sonic.pushKernelQueue(kernel_action)
              form_gui.osmod.sonic.send_threaded(window, values, form_gui)

            self.beacon_trigger_counter = self.beacon_trigger_counter + 1
          except:
            sys.stdout.write("Exception in updateCountdownTimer: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

      elif self.sync_trigger_time != None:
        #sys.stdout.write("sync_trigger_time: " + str(self.sync_trigger_time) + "\n")
        delta = self.sync_trigger_time - nowTimeUtc
        triggered, hours = displayDeltaTime(delta)
        if triggered:
          sys.stdout.write("msg sync triggered\n")
          try:
            send_text = form_gui.window['ml_txrx_sendtext'].get()

            sys.stdout.write("getTimeSyncMultiSection(): " + str(form_gui.osmod.getTimeSyncMultiSection()) + "\n")
            sys.stdout.write("getTxTimeSyncRemainder(): " + str(form_gui.osmod.getTxTimeSyncRemainder()) + "\n")

            if form_gui.osmod.getTimeSyncMultiSection() and form_gui.osmod.getTxTimeSyncRemainder() != "": # multi section TX remainder has priority
              form_gui.window['text_multi_frame_remainder'].update(form_gui.osmod.getTxTimeSyncRemainder() + form_gui.osmod.modulation_object.getTranslatedCallsign())

              self.sync_trigger_time = self.getNextTimeIncrementSync(window, values, form_gui)

              form_gui.osmod.send_TX_TXRX(window, values, form_gui)

              #kernel_action = ocn.KERNEL_TX_NOW
              #form_gui.osmod.sonic.pushKernelQueue(kernel_action)
              #form_gui.osmod.sonic.send_threaded(window, values, form_gui)

            elif send_text.strip() != '' and form_gui.window['cb_time_sync_queue_msg'].get():
              self.sync_trigger_time = self.getNextTimeIncrementSync(window, values, form_gui)

              form_gui.osmod.send_TX_TXRX(window, values, form_gui)

              #kernel_action = ocn.KERNEL_TX_NOW
              #form_gui.osmod.sonic.pushKernelQueue(kernel_action)
              #form_gui.osmod.sonic.send_threaded(window, values, form_gui)

            else:
              form_gui.window['text_multi_frame_remainder'].update("")
              kernel_action = ocn.KERNEL_RX_TIME_SYNC
              form_gui.osmod.sonic.pushKernelQueue(kernel_action)
              form_gui.osmod.sonic.send_threaded(window, values, form_gui)

          except:
            sys.stdout.write("Exception in updateCountdownTimer: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


      elif self.net_start_time != None:
        delta = self.net_start_time - nowTimeUtc
        triggered, hours = displayDeltaTime(delta)
        if triggered or hours == 23:
          form_gui.window['text_net_on_air'].update("ON AIR", text_color='red')
          form_gui.osmod.osmod_net.net_started = True

      else:
        form_gui.window['beacon_clock'].update("")

    def displayDeltaTime(delta):
        tdSeconds = delta.seconds
        tdMinutes, tdSeconds = divmod(abs(tdSeconds), 60)
        tdHours, tdMinutes   = divmod(tdMinutes, 60)

        displayString = "{hours:02d}:{minutes:02d}:{seconds:02d}".format(
                          hours=tdHours,
                          minutes=tdMinutes,
                          seconds=tdSeconds)
        form_gui.window['beacon_clock'].update(displayString)

        if tdHours == 0 and tdMinutes == 0 and tdSeconds == 0:
          sys.stdout.write("beacon \ sync trigger time\n")
          return True, tdHours
        elif tdHours == 23 and tdMinutes == 59 and tdSeconds > 55:
          sys.stdout.write("beacon \ sync trigger time\n")
          return True, tdHours
        else:
          #sys.stdout.write("displayString: " + str(displayString) + "\n")
          return False, tdHours

    def drawLines():
      low_signal_color = self.colors[0]
      #lines_color = self.colors[0] # 'gray' #'black'
      lines_color = 'gray' #'black'
      if (self.chart_timer) == 0:
        #for x in range(0,3100, 100):
        #  #window['graph_density'].draw_line(point_from=(x,0), point_to=(x,100), width=2, color=lines_color)
        #  for y_point in range(4, 100, 4):
        #    window['graph_density'].draw_point((x, y_point), size=8, color=lines_color)

        for y in range(4, 104, 20):
          #window['graph_density'].draw_line(point_from=(0,y), point_to=(3000,y), width=3, color=lines_color)
          for x_point in range(0,3000, 25):
            window['graph_density'].draw_point((x_point, y), size=6, color=lines_color)

      elif (self.chart_timer % 200) == 0:
        #window['graph_density'].draw_line(point_from=(0,4), point_to=(3000,4), width=3, color=lines_color)
        for x_point in range(0,3000, 25):
          window['graph_density'].draw_point((x_point, 4), size=6, color=lines_color)

      #else:
      #  #for x in range(0,3100, 100):
      #  #  window['graph_density'].draw_line(point_from=(x,0), point_to=(x,1), width=2, color=lines_color)
      #  if (self.chart_timer % 40) == 0:
      #    for x_point in range(0,3100, 100):
      #      window['graph_density'].draw_point((x_point, 4), size=8, color=lines_color)


    if(self.window_initialized == False and form_gui.window != None):
      self.window_initialized = True		

      form_gui.osmod.readModemSettingsFromFile(window, "OSMOD_Settings.txt")

      """ set some default values..."""
      form_gui.window['cb_use_prod_modes'].update(True)
      form_gui.osmod.useProdMode()
      #orm_gui.osmod.setInitializationBlock('LB28-3200-I3')
      form_gui.osmod.setInitializationBlock('LB28-1200-I3-FF40')

      form_gui.osmod.setScreenOptions('LB28-4-2-40-N', form_gui, form_gui.osmod.opd.main_settings)  


    if self.window_initialized == True:

      #if False:
      if True:
        if (self.chart_timer % 10) == 0:
          window['graph_density'].Move(0,1)

          drawBackground()

          while form_gui.txwindowQueue.empty() == False:
            txdata = form_gui.txwindowQueue.get_nowait()
            if window['cb_use_preset_message'].get() == True:
              if window['cb_bypass_display_during_test'].get() == False:
                window['ml_txrx_sendtext'].print(str(txdata), end="", text_color='black', background_color = 'white')

          if form_gui.spectralDensityQueue.empty() == False:
            while form_gui.spectralDensityQueue.empty() == False:
              fdd = form_gui.spectralDensityQueue.get_nowait()


            scale = self.waterfall_scale
            num_points = 40

            for plotset in range(250, 2750, 100): 
              fdd = form_gui.osmod.modulation_object.processFddLoHi(fdd, plotset, plotset+100)
              fdd_strongest = form_gui.osmod.modulation_object.getStrongestNFromFdd(fdd, num_points)
              strongest_frequencies = fdd_strongest["frequency"]
              strongest_magnitudes  = fdd_strongest["magnitude"]

              for point_count in range(0,num_points):
                #if strongest_magnitudes[point_count] > scale:
                #  window['graph_density'].draw_point((int(strongest_frequencies[point_count]), 4), size=4, color='blue')
                #else:
                plot_color_index = min((strongest_magnitudes[point_count] / scale) * self.num_colors, self.num_colors-1)
                plot_color = self.colors[int(plot_color_index)]
                window['graph_density'].draw_point((int(strongest_frequencies[point_count]), 4), size=4, color=plot_color)

          if form_gui.disable_timers == False:
            nowTime = datetime.utcnow()
            nowTime = nowTime.replace(microsecond = 0)
            updateClock(nowTime)
            updateCountdownTimer(nowTime)

          drawLines()

        self.chart_timer = self.chart_timer + 1

      #if form_gui.drawitQueue.empty() == False:
      #  tuple_data = form_gui.drawitQueue.get_nowait()
      #  fig = tuple_data[0]
      #  canvas_name = tuple_data[1]
      #  form_gui.plotWaveCanvasDraw(fig, window[canvas_name].tk_canvas)

      """ send on to osmod net """
      try:
        form_gui.net_callback_redirect(window, values)
        #a = 1
        #if form_gui.net_enabled:
        #  form_gui.osmod.osmod_net_dispatcher.event_catchall(window, values)

      except:
        sys.stdout.write("Exception in osmod_net catchall: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

    return()


  def createColors(self):
    sys.stdout.write("createColors\n")
    try:

      hue = 0.5
      saturation = 0.5

      hue = self.waterfall_hue
      saturation = self.waterfall_saturation
      #scale = self.waterfall_scale


      def hsb_to_rgb(h, s, b):
        r,g,b = colorsys.hsv_to_rgb(h, s, b)
        return (int(r *255), int(g*255), int(b*255))

      color1  = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.0)
      color2  = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.05)
      color3  = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.1)
      color4  = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.15)
      color5  = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.2)
      color6  = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.25)
      color7  = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.3)
      color8  = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.35)
      color9  = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.4)
      color10 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.45)
      color11 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.5)
      color12 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.55)
      color13 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.6)
      color14 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.65)
      color15 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.7)
      color16 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.75)
      color17 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.8)
      color18 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.85)
      color19 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.9)
      color20 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 0.95)
      color21 = '#%02x%02x%02x' % hsb_to_rgb(hue, saturation, 1.0)

      num_colors = 20

      #color = '#%02x%02x%02x' % hsb_to_rgb(0.5, 0.7, 0.1)

      #colors = ['red', 'orange', 'yellow', 'green', 'blue', 'purple', 'indigo', 'violet', 'black']
      colors = [color1, color2, color3, color4, color5, color6, color7, color8, color9, color10, color11, color12, color13, color14, color15, color16, color17, color18, color19, color20, color21]
      #colors = []

      return colors, num_colors

    except:
      sys.stdout.write("Exception in createColors: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def event_canvasdrawplotwaveform(self, window, values, form_gui):
    sys.stdout.write("event_canvasdrawplotwaveform\n")

    if(self.window_initialized == True and form_gui.window != None):
      data = form_gui.osmod.mod_psk.modulateChunk8PSK(form_gui.osmod.carrier_frequency_reference, [0,1,1, 0, 1, 0, 1, 1, 1, 0, 1, 1]) 
      t1 = threading.Thread(target=form_gui.osmod.mod_psk.plotWaveCanvas, args=(2400, data, window['chart_canvas_oneoffour'].tk_canvas, ))
      t1.start()


  def event_txrx_c_code(self, window, values, form_gui):
    sys.stdout.write("event_txrx_c_code\n")
    kernel_action = ocn.KERNEL_TXRX_NOW
    form_gui.osmod.sonic.pushKernelQueue(kernel_action)
    form_gui.osmod.sonic.send(window, values, form_gui)




  """ RX Listen / Decode """
  def event_8pskdecoder(self, window, values, form_gui):
    sys.stdout.write("event_8pskdecoder\n")
    try:
      kernel_action = ocn.KERNEL_RX_SQUELCH
      form_gui.osmod.sonic.pushKernelQueue(kernel_action)
      form_gui.osmod.sonic.send_threaded(window, values, form_gui)
    except:
      sys.stdout.write("Exception in event_8pskdecoder: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

  """ TX Send """
  def event_inittest(self, window, values, form_gui):
    sys.stdout.write("event_inittest\n")
    """ start encoder / modulator """
    try:
      form_gui.osmod.send_TX_TXRX(window, values, form_gui)

      """
      kernel_action = ocn.KERNEL_TX_NOW
      form_gui.osmod.sonic.pushKernelQueue(kernel_action)
      form_gui.osmod.sonic.send_threaded(window, values, form_gui)

      if form_gui.osmod.getDecoderRunning() == True:
        form_gui.osmod.setDecoderRunning(False)

      kernel_action = ocn.KERNEL_RX_SQUELCH
      form_gui.osmod.sonic.pushKernelQueue(kernel_action)
      form_gui.osmod.sonic.send_threaded(window, values, form_gui)
      """

    except:
      sys.stdout.write("Exception in event_inittest: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

  """ TXRX """
  def event_txrx_c_code_2(self, window, values, form_gui):
    sys.stdout.write("event_txrx_c_code_2\n")
    try:
      kernel_action = ocn.KERNEL_TXRX_NOW
      form_gui.osmod.sonic.pushKernelQueue(kernel_action)
      form_gui.osmod.sonic.send_threaded(window, values, form_gui)

      if form_gui.osmod.getDecoderRunning() == True:
        form_gui.osmod.setDecoderRunning(False)

      #kernel_action = ocn.KERNEL_RX_SQUELCH
      #form_gui.osmod.sonic.pushKernelQueue(kernel_action)
      #form_gui.osmod.sonic.send_threaded(window, values, form_gui)


    except:
      sys.stdout.write("Exception in event_txrx_c_code_2: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

  """ Stop Tx """
  def event_stoptx(self, window, values, form_gui):
    sys.stdout.write("event_stoptx\n")
    try:
      kernel_action = ocn.KERNEL_TX_STOP
      form_gui.osmod.sonic.pushKernelQueue(kernel_action)
      form_gui.osmod.sonic.send_threaded(window, values, form_gui)

      form_gui.osmod.setDecoderRunning(False)

      kernel_action = ocn.KERNEL_RX_STOP
      form_gui.osmod.sonic.pushKernelQueue(kernel_action)
      form_gui.osmod.sonic.send_threaded(window, values, form_gui)

      form_gui.window['combo_lds_converge_options'].update("Stop")

      form_gui.osmod.setConvergeOptionsLDS("Stop")

    except:
      sys.stdout.write("Exception in event_stoptx: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

  """ Stop Listening / Decoder """
  def event_stop8pskdecoder(self, window, values, form_gui):
    sys.stdout.write("event_stop8pskdecoder\n")
    try:
      form_gui.osmod.setDecoderRunning(False)

      kernel_action = ocn.KERNEL_RX_STOP
      form_gui.osmod.sonic.pushKernelQueue(kernel_action)
      form_gui.osmod.sonic.send_threaded(window, values, form_gui)

      #form_gui.osmod.stopEncoder()
      #form_gui.osmod.stopDecoder()
      #form_gui.osmod.resetAll()
    except:
      sys.stdout.write("Exception in event_stop8pskdecoder: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")





  def event_sliderfftaperture(self, window, values, form_gui):
    sys.stdout.write("event_sliderfftaperture\n")
    aperture = float(values['slider_fft_aperture'])
    form_gui.osmod.setAperture(aperture)

  def event_sliderlowfreqbiasfilter(self, window, values, form_gui):
    sys.stdout.write("event_sliderlowfreqbiasfilter\n")
    bias = values['slider_low_freq_bias_filter']
    form_gui.osmod.setBiasFilterValue(bias)


  def event_slidersignalingain(self, window, values, form_gui):
    sys.stdout.write("event_slidersignalingain\n")
    gain = values['slider_signal_ingain']
    form_gui.osmod.setInputGain(gain)

  def event_slidersignaloutgain(self, window, values, form_gui):
    sys.stdout.write("event_slidersignaloutgain\n")
    gain = values['slider_signal_outgain']
    form_gui.osmod.setOutputGain(gain)


  def event_slider_waterfall(self, window, values, form_gui):
    sys.stdout.write("event_slider_waterfall\n")
    self.waterfall_hue = values['slider_waterfall_hue']
    self.waterfall_saturation = values['slider_waterfall_saturation']
    self.waterfall_scale = values['slider_waterfall_scale']

    self.colors, self.num_colors = self.createColors()




  def event_sliderchart1xmag(self, window, values, form_gui):
    sys.stdout.write("event_sliderchart1xmag\n")
    chart1_xmag = values['slider_chart1_xmag']
    chart1_ymag = values['slider_chart1_ymag']
    chart2_xmag = values['slider_chart2_xmag']
    chart2_ymag = values['slider_chart2_ymag']
    #form_gui.osmod.demodulation_object.re_drawWaveCharts(chart1_xmag, chart2_xmag, chart1_ymag, chart2_ymag)
    form_gui.osmod.analysis.re_drawWaveCharts(chart1_xmag, chart2_xmag, chart1_ymag, chart2_ymag)

  def event_testit(self, window, values, form_gui):
    sys.stdout.write("event_testit\n")
    test = OsmodTest(form_gui.osmod, window)
    mode = values['combo_main_modem_modes']

    chunk_num = values['combo_chunk_options'].split(':')[0]
    amplitude = values['slider_amplitude']
    carrier_separation_override = values['slider_carrier_separation']

    routine_type = values['combo_test_routine_options']

    if values['cb_use_prod_modes'] == True:
      form_gui.osmod.useProdMode()
      mode = values['combo_main_modem_prod_modes']
    else:
      form_gui.osmod.useTestMode()
      mode = values['combo_main_modem_modes']


    test.testRoutines(values, mode, routine_type, chunk_num, carrier_separation_override, amplitude)

    form_gui.osmod.test_counter = form_gui.osmod.test_counter + 1
    form_gui.window['text_sequential_test_counter'].update(str(form_gui.osmod.test_counter))

  def getRealMode(self, window, values, form_gui):
    if values['cb_use_prod_modes'] == True:
      form_gui.osmod.useProdMode()
      mode = values['combo_main_modem_prod_modes']
    else:
      form_gui.osmod.useTestMode()
      mode = values['combo_main_modem_modes']

    return mode

  def event_resettestcounter(self, window, values, form_gui):
    sys.stdout.write("event_resettestcounter\n")

    form_gui.osmod.test_counter = 0
    form_gui.window['text_sequential_test_counter'].update(str(form_gui.osmod.test_counter))




  def event_btn_slider_awgn(self, window, values, form_gui):
    sys.stdout.write("event_btn_slider_awgn\n")
    awgn = values['btn_slider_awgn']
    form_gui.osmod.setSliderAwgn(awgn)

  def event_slider_amplitude(self, window, values, form_gui):
    sys.stdout.write("event_slider_amplitude\n")
    amplitude = values['slider_amplitude']
    form_gui.osmod.setSliderAmplitude(amplitude)



  def event_slider_signal_detect_sensitivity(self, window, values, form_gui):
    sys.stdout.write("event_slider_signal_detect_sensitivity\n")

    form_gui.osmod.setDetectSensitivity(values['slider_signal_detect_sensitivity'])



  def event_slider_carrier_separation(self, window, values, form_gui):
    sys.stdout.write("event_slider_carrier_separation\n")
    carrier_separation = values['slider_carrier_separation']
    form_gui.osmod.setSliderCarrierSeparation(carrier_separation)


  def event_testit2(self, window, values, form_gui):
    sys.stdout.write("event_testit\n")


    form_gui.osmod.test_counter = form_gui.osmod.test_counter + 1
    form_gui.window['text_sequential_test_counter'].update(str(form_gui.osmod.test_counter))

    test = OsmodTest(form_gui.osmod, window)
    mode = values['combo_main_modem_modes']
    noise = values['btn_slider_awgn']
    text_num = values['combo_text_options'].split(':')[0]
    chunk_num = values['combo_chunk_options'].split(':')[0]
    amplitude = values['slider_amplitude']

    carrier_separation_override = values['slider_carrier_separation']

    form_gui.osmod.writeModeToCache(mode, form_gui, values)

    if values['cb_use_prod_modes'] == True:
      form_gui.osmod.useProdMode()
      mode = values['combo_main_modem_prod_modes']
    else:
      form_gui.osmod.useTestMode()
      mode = values['combo_main_modem_modes']



    test.testRoutine2(mode, form_gui, values, noise, text_num, chunk_num, carrier_separation_override, amplitude, True)

  """ reset all values for the selected mode back to the default values"""
  def event_reset(self, window, values, form_gui):
    sys.stdout.write("event_reset\n")
    mode = values['combo_main_modem_modes']
    form_gui.osmod.resetMode(form_gui, mode)
    #form_gui.osmod.updateCachedSettings(values, form_gui)


  def event_reset_all(self, window, values, form_gui):
    sys.stdout.write("event_reset_all\n")

  def event_overridesampling16k(self, window, values, form_gui):
    sys.stdout.write("event_overridesampling16k\n")

    try:
      mode = values['combo_main_modem_modes']
      #sample_rate = int(form_gui.osmod.getInitBlockParam(mode, 'sample_rate'])
      sample_rate = form_gui.osmod.getParam(mode, 'sample_rate')
      #block_size  = int(form_gui.osmod.getInitBlockParam(mode, 'symbol_block_size'])
      block_size  = form_gui.osmod.getParam(mode, 'symbol_block_size')
      if values['cb_override_sampling16k'] == True:
        form_gui.window['cb_enable_sample_rate_override'].update(True)
        form_gui.window['cb_override_blocksize'].update(True)
        form_gui.window['in_sample_rate_override'].update(sample_rate * 2)
        form_gui.window['in_symbol_block_size'].update(block_size * 2)
        form_gui.osmod.sample_rate = sample_rate
        form_gui.osmod.symbol_block_size  = block_size
      else:
        form_gui.window['cb_enable_sample_rate_override'].update(False)
        form_gui.window['cb_override_blocksize'].update(False)
        form_gui.window['in_sample_rate_override'].update(sample_rate)
        form_gui.window['in_symbol_block_size'].update(block_size)

    except:
      sys.stdout.write("Exception in event_overridesampling16k: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_overridestandard48k(self, window, values, form_gui):
    sys.stdout.write("event_overridestandard48k\n")

    try:
      #mode = values['combo_main_modem_modes']

      mode = self.getRealMode(window, values, form_gui)

      #sample_rate = int(form_gui.osmod.getInitBlockParam(mode, 'sample_rate'])
      sample_rate = form_gui.osmod.getParam(mode, 'sample_rate')
      #block_size  = int(form_gui.osmod.getInitBlockParam(mode, 'symbol_block_size'])
      block_size  = form_gui.osmod.getParam(mode, 'symbol_block_size')

      if values['cb_override_standard48k'] == True:
        form_gui.window['cb_enable_sample_rate_override'].update(True)
        form_gui.window['cb_override_blocksize'].update(True)
        form_gui.window['in_sample_rate_override'].update(sample_rate * 6)
        form_gui.window['in_symbol_block_size'].update(block_size * 6)
        form_gui.osmod.sample_rate = sample_rate
        form_gui.osmod.symbol_block_size  = block_size
        #form_gui.osmod.sample_rate = sample_rate * 6
        #form_gui.osmod.symbol_block_size  = block_size * 6
      else:
        form_gui.window['cb_enable_sample_rate_override'].update(False)
        form_gui.window['cb_override_blocksize'].update(False)
        form_gui.window['in_sample_rate_override'].update(sample_rate)
        form_gui.window['in_symbol_block_size'].update(block_size)

    except:
      sys.stdout.write("Exception in event_overridestandard48k: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def event_btn_re_decode(self, window, values, form_gui):
    sys.stdout.write("event_btn_re_decode\n")

    try:
      form_gui.osmod.setDecoderRunning(False)

      kernel_action = ocn.KERNEL_RX_STOP
      form_gui.osmod.sonic.pushKernelQueue(kernel_action)
      form_gui.osmod.sonic.send_threaded(window, values, form_gui)

      kernel_action = ocn.KERNEL_RE_DECODE
      form_gui.osmod.sonic.pushKernelQueue(kernel_action)
      form_gui.osmod.sonic.send_threaded(window, values, form_gui)

      """
      #lds_selector = int(values['combo_re_decode_selector'])
      #form_gui.osmod.override_resample_params = True
      #form_gui.osmod.lds_selector = lds_selector

      form_gui.window['cb_test_routine_use_audio_sample'].update(True)
      form_gui.window['combo_audio_sample_name'].update(value = 'sampled_audio.wav')
    
      test = form_gui.osmod.test  #OsmodTest(form_gui.osmod, window)
      mode = values['combo_main_modem_modes']
      noise = values['btn_slider_awgn']
      text_num = values['combo_text_options'].split(':')[0]
      chunk_num = values['combo_chunk_options'].split(':')[0]
      amplitude = values['slider_amplitude']
      carrier_separation_override = values['slider_carrier_separation']

      form_gui.osmod.writeModeToCache(mode, form_gui, values)

      #if values['cb_use_prod_modes'] == True:
      #  form_gui.osmod.useProdMode()
      #  mode = values['combo_main_modem_prod_modes']
      #else:
      #  form_gui.osmod.useTestMode()
      #  mode = values['combo_main_modem_modes']

      #test.testRoutine2(mode, form_gui, values, noise, text_num, chunk_num, carrier_separation_override, amplitude, True)
      center_frequency = form_gui.osmod.getCenterFrequency()
      audio_array = form_gui.osmod.modulation_object.readFileWav('sampled_audio.wav')
      audio_array = audio_array * 0.00001 * float(amplitude)

      frequency = form_gui.osmod.calcCarrierFrequenciesSR(center_frequency, carrier_separation_override, form_gui.osmod.getRxSampleRate())
      test.test_decode(audio_array, frequency, center_frequency, False, False, "", chunk_num, True)

      form_gui.window['cb_test_routine_use_audio_sample'].update(False)

      #auto_correct_lds = form_gui.window['cb_enable_block_level_resample_auto_correct'].get()
      #auto_correct_fs  = form_gui.window['cb_enable_auto_correct_frequency_only'].get()

      #if auto_correct_lds or auto_correct_fs:
      #  form_gui.window['combo_re_decode_selector'].update(value = str((lds_selector + 1) % 2 ))
      #form_gui.osmod.override_resample_params = False
      """

    except:
      sys.stdout.write("Exception in event_btn_re_decode: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def event_btn_load_solve_data(self, window, values, form_gui):
    sys.stdout.write("event_btn_load_solve_data\n")
    try:
      filename = form_gui.window['in_solve_data_filename'].get()
      mode = form_gui.osmod.getRealMode(values, form_gui)
      dict_best_so_far = form_gui.osmod.loadSolveData(mode, filename)
    except:
      sys.stdout.write("Exception in event_btn_load_solve_data: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def event_btn_save_modem_settings(self, window, values, form_gui):
    sys.stdout.write("event_btn_save_modem_settings\n")

    try:
      form_gui.osmod.writeModemSettingsToFile(window, "OSMOD_Settings.txt")
    except:
      sys.stdout.write("Exception in event_btn_save_modem_settings: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def event_save(self, window, values, form_gui):
    sys.stdout.write("event_save\n")
    form_gui.osmod.opd.writeMainDictionaryToFile("osmod_main_settings.txt", values)

    form_gui.osmod.updateCachedSettings(values, form_gui)

  """
  def event_combo_select_timing_choice(self, window, values, form_gui):
    sys.stdout.write("event_combo_select_timing_choice\n")
    try:
      mode = values['combo_main_modem_prod_modes']
      self.update_max_chars(window, values, form_gui, mode)

      window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_15_seconds)

    except:
      sys.stdout.write("Exception in event_combo_select_timing_choice: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")
  """

  def update_max_chars(self, window, values, form_gui, mode):
    sys.stdout.write("update_max_chars\n")

    try:
      #timing = values['combo_select_timing_choice']
      max_chars = 64

      beacon_mode_checked = form_gui.window['cb_enable_beacon_mode'].get()
      sync_mode_checked = form_gui.window['cb_enable_sync_rx_processing_timing'].get()
      if beacon_mode_checked:

        if mode == "LB28-1600-I3-FEC":
          max_chars = 30
        elif mode == "LB28-1600-I3":
          max_chars = 68
        elif mode == "LB28-3200-I3-FEC":
          max_chars = 62
        elif mode == "LB28-3200-I3":
          max_chars = 58
        elif mode == "LB28-6400-I3-FEC":
          max_chars = 52
        elif mode == "LB28-6400-I3":
          max_chars = 48
        elif mode == "LB28-12800-I3-FEC":
          max_chars = 42
        elif mode == "LB28-12800-I3":
          max_chars = 38
        elif mode == "LB28-25600-I3":
          max_chars = 28
      elif sync_mode_checked:
        if mode == "LB28-1600-I3-FEC":
          max_chars = 60
        elif mode == "LB28-1600-I3":
          max_chars = 136
        elif mode == "LB28-3200-I3-FEC":
          max_chars = 124
        elif mode == "LB28-3200-I3":
          max_chars = 116
        elif mode == "LB28-6400-I3-FEC":
          max_chars = 104
        elif mode == "LB28-6400-I3":
          max_chars = 96
        elif mode == "LB28-12800-I3-FEC":
          max_chars = 84
        elif mode == "LB28-12800-I3":
          max_chars = 76
        elif mode == "LB28-25600-I3":
          max_chars = 56
      else:
        max_chars = 64

      sys.stdout.write("mode: " + str(mode) + "\n")
      sys.stdout.write("max_chars: " + str(max_chars) + "\n")

      #form_gui.window['combo_max_message_length'].update(value = str(max_chars))

    except:
      sys.stdout.write("Exception in event_combomainmodemprodmodes: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def updateBeaconOptions(self, window, values, form_gui, mode):
    sys.stdout.write("updateBeaconOptions\n")

    try:
      #mode = values['combo_main_modem_prod_modes']
      use_shortened_beacon_modes_list = False
      if mode == "LB28-12800-I3":
        use_shortened_beacon_modes_list = True
      if mode == "LB28-25600-I3":
        use_shortened_beacon_modes_list = True
      if mode == "LB28-25600-I3E":
        use_shortened_beacon_modes_list = True


      if use_shortened_beacon_modes_list == True:
        combo_beacon_timer_interval  = '--Off--,5 Minutes,10 Minutes,15 Minutes,30 Minutes,45 Minutes'.split(',')
        window['combo_settings_beacon_timer_interval'].update(values=combo_beacon_timer_interval)
      else:
        window['combo_settings_beacon_timer_interval'].update(values=form_gui.combo_beacon_timer_interval)


    except:
      sys.stdout.write("Exception in updateBeaconOptions: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_combomainmodemprodmodes(self, window, values, form_gui):
    sys.stdout.write("event_combomainmodemprodmodes\n")

    try:
      form_gui.osmod.useProdMode()
      form_gui.window['cb_use_prod_modes'].update(True)
      mode = values['combo_main_modem_prod_modes']

      self.update_max_chars(window, values, form_gui, mode)
      #self.updateBeaconOptions(window, values, form_gui, mode)

      form_gui.osmod.setTxTimeSyncRemainder("")


      if form_gui.window['cb_enable_squelch_rx_processing'].get(): 
        mode_blocksize = int(mode.split('-')[1])
        is_48k = "-48K" in mode

        if is_48k:
          form_gui.osmod.setDetectSensitivity(1)
          form_gui.window['slider_signal_detect_sensitivity'].update(1)
        elif mode_blocksize == 1200:
          #form_gui.osmod.setDetectSensitivity(1.3)
          #form_gui.window['slider_signal_detect_sensitivity'].update(1.3)
          form_gui.osmod.setDetectSensitivity(0.6)
          form_gui.window['slider_signal_detect_sensitivity'].update(0.6)
        elif mode_blocksize == 1600:
          form_gui.osmod.setDetectSensitivity(0.9)
          form_gui.window['slider_signal_detect_sensitivity'].update(0.9)
        elif mode_blocksize < 2400:
          form_gui.osmod.setDetectSensitivity(2)
          form_gui.window['slider_signal_detect_sensitivity'].update(2)
        elif mode_blocksize <= 6400:
          form_gui.osmod.setDetectSensitivity(8)
          form_gui.window['slider_signal_detect_sensitivity'].update(8)
        else:
          form_gui.osmod.setDetectSensitivity(10)
          form_gui.window['slider_signal_detect_sensitivity'].update(10)


      if form_gui.osmod.sonic.kernel_thread_initialized == True:
        form_gui.osmod.setDecoderRunning(False)

        kernel_action = ocn.KERNEL_SDD_STOP
        form_gui.osmod.sonic.pushKernelQueue(kernel_action)
        form_gui.osmod.sonic.send_threaded(window, values, form_gui)

        form_gui.osmod.sonic.setMode(mode)

        kernel_action = ocn.KERNEL_REINITIALIZE
        form_gui.osmod.sonic.pushKernelQueue(kernel_action)
        form_gui.osmod.sonic.send_threaded(window, values, form_gui)
      else:
        form_gui.osmod.setInitializationBlock(mode)

      if form_gui.osmod.sample_rate == 48000:
        form_gui.window['cb_enable_automatic_mode_detection'].update(False)


      form_gui.window['text_info_description'].update(str(form_gui.osmod.getInitBlockParam(mode, 'info')))
    except:
      sys.stdout.write("Exception in event_combomainmodemprodmodes: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def event_mainmodemmodes(self, window, values, form_gui):
    sys.stdout.write("event_mainmodemmodes\n")

    form_gui.osmod.useTestMode()

    form_gui.window['cb_use_prod_modes'].update(False)

    mode = values['combo_main_modem_modes']

    form_gui.osmod.setInitializationBlock(mode)

    form_gui.osmod.setScreenOptions(mode, form_gui, form_gui.osmod.opd.main_settings)

    form_gui.window['text_info_description'].update(str(form_gui.osmod.getInitBlockParam(mode, 'info')))

  def event_randomstandingwaveoffset(self, window, values, form_gui):
    sys.stdout.write("event_randomstandingwaveoffset\n")
    rand_num = random.randint(0,1000)
    form_gui.window['in_standingwavelocation'].update(rand_num/1000)
    rand_num = random.randint(0,14)
    form_gui.window['combo_standingwave_pattern'].update(form_gui.combo_standingwave_pattern_options[rand_num])
    sys.stdout.write("combo_standingwave_pattern_options: " + str(form_gui.combo_standingwave_pattern_options[rand_num]) + "\n")


  def event_generatetestdata(self, window, values, form_gui):
    sys.stdout.write("event_generatetestdata\n")
    test_type = values['option_random_choices']
    plus_minus_amount = form_gui.window['in_random_plus_minus'].get()
    increments = form_gui.window['in_random_increments'].get()
    num_cycles = form_gui.window['in_random_numcycles'].get()
    form_gui.osmod.analysis.generateTestData(form_gui, window, values, test_type, plus_minus_amount, increments, num_cycles)

  def event_filter1matchtype(self, window, values, form_gui):
    sys.stdout.write("event_filter1matchtype\n")

    match_type = values['combo_filter1_matchtype']
    if match_type == 'Mode Name ==':
      sys.stdout.write("match Mode Name\n")
      selections = form_gui.combo_modem_modes
      #form_gui.window['combo_analysis_modes'].update(values=selections)
      #form_gui.window['combo_analysis_modes'].update(selections[0])

    elif match_type == 'Pattern Type ==':
      sys.stdout.write("match Pattern Type\n")
      selections = form_gui.combo_standingwave_pattern_options
      #form_gui.window['combo_analysis_modes'].update(values=selections)
      #form_gui.window['combo_analysis_modes'].update(selections[0])

    elif match_type == 'Preset Pattern ==':
      sys.stdout.write("match Preset Pattern\n")
      selections = form_gui.combo_standingwave_patterns
      #form_gui.window['combo_analysis_modes'].update(values=selections)
      #form_gui.window['combo_analysis_modes'].update(selections[0])

    elif match_type == 'AWGN ==':
      sys.stdout.write("match AWGN Value\n")
      data = form_gui.osmod.analysis.readDataFromFile()
      selections = form_gui.osmod.analysis.obtainDatasetValuesSingle(data, ocn.DATA_NOISE_FACTOR)
      #form_gui.window['combo_analysis_modes'].update(values=selections)
      #form_gui.window['combo_analysis_modes'].update(selections[0])

    elif match_type == 'Pulse Shape ==':
      sys.stdout.write("match Pulse Shape\n")
      data = form_gui.osmod.analysis.readDataFromFile()
      selections = form_gui.osmod.analysis.obtainDatasetValuesDouble(data, ocn.DATA_RRC_ALPHA, ocn.DATA_RRC_T)

    elif match_type == 'Pulse Train Length ==':
      #sys.stdout.write("match Pulse Shape\n")
      data = form_gui.osmod.analysis.readDataFromFile()
      selections = form_gui.osmod.analysis.obtainDatasetValuesSingle(data, ocn.DATA_PULSE_TRAIN_LENGTH)

    elif match_type == 'Disposition ==':
      data = form_gui.osmod.analysis.readDataFromFile()
      selections = form_gui.osmod.analysis.obtainDatasetValuesSingle(data, ocn.DATA_DISPOSITION)




    form_gui.window['combo_analysis_modes'].update(values=selections)
    form_gui.window['combo_analysis_modes'].update(selections[0])
  

  def event_enable_block_level_resample_auto_correct(self, window, values, form_gui):
    sys.stdout.write("event_enable_block_level_resample_auto_correct\n")
    form_gui.window['cb_enable_auto_correct_frequency_only'].update(False)

  def event_enable_auto_correct_frequency_only(self, window, values, form_gui):
    sys.stdout.write("event_enable_auto_correct_frequency_only\n")
    form_gui.window['cb_enable_block_level_resample_auto_correct'].update(False)


  def event_cb_test_show_czt_frequencies(self, window, values, form_gui):
    sys.stdout.write("event_cb_test_show_czt_frequencies\n")



  def event_cb_continuous_decode(self, window, values, form_gui):
    sys.stdout.write("event_cb_continuous_decode\n")
    continuous = form_gui.window['cb_continuous_decode'].get()
    if continuous:
      form_gui.osmod.sonic.continuous = True
    else:
      form_gui.osmod.sonic.continuous = False


  def event_combo_settings_beacon_timer_interval(self, window, values, form_gui):
    sys.stdout.write("event_combo_settings_beacon_timer_interval\n")
    try:
      #timer_interval = form_gui.window['combo_settings_beacon_timer_interval'].get()
      #if timer_interval == "30 Minutes":
      #  window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_30_minutes)
      #elif timer_interval == "1 Hour":
      #  window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_1_hour)

      beacon_enabled = form_gui.window['cb_enable_beacon_mode'].get()
      if beacon_enabled:

        timer_interval = form_gui.window['combo_settings_beacon_timer_interval'].get()
        self.updateBeaconModes(timer_interval, window, form_gui)

        #if timer_interval == "1 Minute":
        #  window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_1_minute)
        #  window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_beacon_1_minute[5])

        self.beacon_trigger_time = self.getNextTimeIncrementBeacon(window, values, form_gui)

      else:
        self.beacon_trigger_time = None

    except:
      sys.stdout.write("Exception in event_combo_settings_beacon_timer_interval: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")




  def getNextTimeIncrementBeacon(self, window, values, form_gui):
    sys.stdout.write("getNextTimeIncrementBeacon\n")
    try:
      cycle_basis_mins = 1 # default 1 min cycle basis

      timer_interval = form_gui.window['combo_settings_beacon_timer_interval'].get()
      #if timer_interval == "1 Minute":
      #  increment_type = "Minutes"
      #  inc_amount = 1
      if timer_interval == "5 Minutes":
        increment_type = "Minutes"
        inc_amount = 1
        self.beacon_modulo = 5
      elif timer_interval == "10 Minutes":
        increment_type = "Minutes"
        inc_amount = 2
        self.beacon_modulo = 5
        cycle_basis_mins = 2
      elif timer_interval == "15 Minutes":
        increment_type = "Minutes"
        inc_amount = 1
        self.beacon_modulo = 15
        cycle_basis_mins = 1
      elif timer_interval == "30 Minutes":
        increment_type = "Minutes"
        inc_amount = 2
        self.beacon_modulo = 15
        cycle_basis_mins = 2
      elif timer_interval == "45 Minutes":
        increment_type = "Minutes"
        inc_amount = 1
        self.beacon_modulo = 45
      #elif timer_interval == "1 Hour":
      #  increment_type = "Hours"
      #  inc_amount = 1
      #  cycle_basis_mins = 2
      #elif timer_interval == "2 Hours":
      #  increment_type = "Hours"
      #  inc_amount = 2
      #  cycle_basis_mins = 2
      elif timer_interval == "--Off--":
        return None

      now = datetime.utcnow()
      if increment_type == "Minutes":
        minutes = (now.minute // inc_amount + 1) * inc_amount

        if cycle_basis_mins == 2 and (minutes % 2) == 1:
          minutes = minutes + 1

        hours = now.hour + (minutes // 60)
        next_interval = now.replace(second = 0, minute = minutes % 60, hour = hours % 24, day = now.day + (hours // 24) )

        sys.stdout.write("next_interval: " + next_interval.strftime("%H:%M") + "\n")
      elif increment_type == "Hours":
        hours = (now.hour // inc_amount + 1) * inc_amount
        next_interval = now.replace(second = 0, minute = 0, hour = hours % 24, day = now.day + (hours // 24) )

        sys.stdout.write("next_interval: " + next_interval.strftime("%H:%M") + "\n")

      return next_interval
    except:
      sys.stdout.write("Exception in getNextTimeIncrementBeacon: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def getNextTimeIncrementSync(self, window, values, form_gui):
    sys.stdout.write("getNextTimeIncrementSync\n")
    try:

      timer_interval = form_gui.window['option_syncmsg_timer_interval'].get()
      if timer_interval == "20 Seconds":
        increment_type = "Seconds"
        inc_amount = 20
      elif timer_interval == "30 Seconds":
        increment_type = "Seconds"
        inc_amount = 30
      elif timer_interval == "1 Minute":
        increment_type = "Minutes"
        inc_amount = 1

      now = datetime.utcnow()
      sys.stdout.write("seconds 1: " + str(now.second) + "\n")

      if increment_type == "Seconds":
        if inc_amount == 20:
          seconds = (((now.second + 10) // inc_amount) * inc_amount) + 10
          minutes = now.minute
          if now.second >=5 and now.second <= 10 and seconds == 10:
            seconds = 30
          elif now.second >=25 and now.second <= 30 and seconds == 30:
            seconds = 50
          elif now.second >=45 and now.second <= 50 and seconds == 50:
            seconds = 10
            minutes = minutes + 1
        elif inc_amount == 30:
          seconds = (((now.second + 15) // inc_amount) * inc_amount) + 15
          minutes = now.minute
          if now.second >=10 and now.second <= 15 and seconds == 15:
            seconds = 45
          elif now.second >=40 and now.second <= 45 and seconds == 45:
            seconds = 15
            minutes = minutes + 1
      else:
        if now.second >= 28:
          minutes = now.minute + 1
        else:
          minutes = now.minute

        seconds = 30


      sys.stdout.write("seconds: " + str(seconds) + "\n")
      sys.stdout.write("minutes: " + str(minutes) + "\n")

        #if ((seconds + 10 )% 20) < 1:
        #  seconds = (((now.second + 10) // inc_amount) * inc_amount) + 20 + 10

      if True:
        hours = now.hour

        if seconds >= 60:
          minutes = minutes + 1
          seconds = seconds - 60

        if minutes >= 60:
          hours = hours + 1
          minutes = minutes - 60

        if hours >= 24:
          hours = hours - 24

        next_interval = now.replace(second=seconds, minute=minutes , hour=hours)
        
        sys.stdout.write("next_interval: " + next_interval.strftime("%H:%M:%S") + "\n")

      return next_interval
    except:
      sys.stdout.write("Exception in getNextTimeIncrementSync: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_cb_enable_multi_section_message(self, window, values, form_gui):
    sys.stdout.write("event_cb_enable_multi_section_message\n")

    enabled = form_gui.window['cb_enable_multi_section_message'].get()

    form_gui.osmod.setTimeSyncMultiSection(enabled)

    self.updateEOMCallsignCheckbox(window, values, form_gui, enabled)



  def event_cb_enable_crc(self, window, values, form_gui):
    sys.stdout.write("event_cb_enable_crc\n")
    crc_enabled = form_gui.window['cb_enable_crc'].get()
    form_gui.osmod.setCrcEnabled(crc_enabled)


  def event_option_beacon_one_in_n(self, window, values, form_gui):
    sys.stdout.write("event_option_beacon_one_in_n\n")

    try:
      tx_to_rx = form_gui.window['option_beacon_one_in_n'].get()
      if tx_to_rx == "1 in 5":
        self.beacon_modulo = 5
      elif tx_to_rx == "1 in 10":
        self.beacon_modulo = 10
      elif tx_to_rx == "1 in 20":
        self.beacon_modulo = 20
    except:
      sys.stdout.write("Exception in event_option_beacon_one_in_n: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_option_syncmsg_timer_interval(self, window, values, form_gui):
    sys.stdout.write("event_option_syncmsg_timer_interval\n")

    try:
      sync_enabled = form_gui.window['cb_enable_sync_rx_processing_timing'].get()

      if sync_enabled:
        timer_interval = form_gui.window['option_syncmsg_timer_interval'].get()
        self.updateTimeSyncModes(timer_interval, window, form_gui)

        """
        timer_interval = form_gui.window['option_syncmsg_timer_interval'].get()
        if timer_interval == "20 Seconds":
          window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_rx_sync_20_sec)
          window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_rx_sync_20_sec[3])
        elif timer_interval == "30 Seconds":
          window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_rx_sync_30_sec)
          window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_rx_sync_30_sec[0])
        elif timer_interval == "1 Minute":
          window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_rx_sync_1_min)
          window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_rx_sync_1_min[0])
        """

        self.sync_trigger_time = self.getNextTimeIncrementSync(window, values, form_gui)
    except:
      sys.stdout.write("Exception in event_option_syncmsg_timer_interval: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_cb_enable_osmod_net(self, window, values, form_gui):
    sys.stdout.write("event_cb_enable_osmod_net\n")
    try:
      if values['cb_enable_osmod_net'] == True:
        form_gui.net_callback_redirect = form_gui.NetCallbackRedirectReal

        form_gui.net_enabled = True
        form_gui.window['tab_main_phase_charts2'].update(disabled=False)
        form_gui.window['cb_enable_squelch_rx_processing'].update(False)
        form_gui.window['cb_enable_sync_rx_processing_timing'].update(False)
        form_gui.window['cb_enable_beacon_mode'].update(False)
        self.beacon_trigger_time = None
        self.sync_trigger_time = None
        form_gui.window['beacon_clock'].update("--:--:--")

        start_time = form_gui.window['input_starttime'].get().strip()
        sys.stdout.write("start_time: " + start_time + "\n")
        if start_time != '':
          time_now = datetime.utcnow()
          starthour = int(start_time.split(':')[0])
          startmin  = int(start_time.split(':')[1])
          self.net_start_time = datetime(time_now.year, time_now.month, time_now.day, starthour, startmin, 0, 0)

      else:
        form_gui.net_callback_redirect = form_gui.NetCallbackRedirectNull

        form_gui.net_enabled = False
        form_gui.window['tab_main_phase_charts2'].update(disabled=True)
        form_gui.window['text_net_on_air'].update("")
        self.net_start_time = None
    except:
      sys.stdout.write("Exception in event_cb_enable_osmod_net: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def updateTimeSyncModes(self, timer_interval, window, form_gui):

    try:
      crc_filter_enabled = window['cb_enable_crc_filter'].get()
      crc_filter_type    = window['combo_crc_filter_types'].get()

      currently_selected_mode = window['combo_main_modem_prod_modes'].get()
      default_timesync_mode = currently_selected_mode
      sys.stdout.write("currently_selected_mode: " + str(currently_selected_mode) + "\n")

      default_mode = ""

      if crc_filter_enabled:
        if crc_filter_type == "VC":
          window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_rx_sync_VC)
          if currently_selected_mode not in form_gui.combo_modem_prod_modes_rx_sync_VC:
            default_timesync_mode = form_gui.osmod.getDefaultTimeSyncMode("VC")

        elif crc_filter_type == "VCE":
          window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_rx_sync_VCE)
          if currently_selected_mode not in form_gui.combo_modem_prod_modes_rx_sync_VCE:
            default_timesync_mode = form_gui.osmod.getDefaultTimeSyncMode("VCE")

        window['combo_main_modem_prod_modes'].update(default_timesync_mode)
        form_gui.osmod.setInitializationBlock(default_timesync_mode)

      elif timer_interval == "20 Seconds":
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_rx_sync_20_sec)
        default_mode = form_gui.combo_modem_prod_modes_rx_sync_20_sec[3]
        form_gui.osmod.setDetectSensitivity(2)
        form_gui.window['slider_signal_detect_sensitivity'].update(2)
      elif timer_interval == "30 Seconds":
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_rx_sync_30_sec)
        default_mode = form_gui.combo_modem_prod_modes_rx_sync_30_sec[0]
        form_gui.osmod.setDetectSensitivity(10)
        form_gui.window['slider_signal_detect_sensitivity'].update(10)
      elif timer_interval == "1 Minute":
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_rx_sync_1_min)
        default_mode = form_gui.combo_modem_prod_modes_rx_sync_1_min[0]
        form_gui.osmod.setDetectSensitivity(10)
        form_gui.window['slider_signal_detect_sensitivity'].update(10)

      if default_mode != "":
        window['combo_main_modem_prod_modes'].update(default_mode)
        form_gui.osmod.setInitializationBlock(default_mode)

    except:
      sys.stdout.write("Exception in updateTimeSyncModes: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def updateBeaconModes(self, timer_interval, window, form_gui):

    try:

      crc_filter_enabled = window['cb_enable_crc_filter'].get()
      crc_filter_type    = window['combo_crc_filter_types'].get()

      currently_selected_mode = window['combo_main_modem_prod_modes'].get()
      default_beacon_mode = currently_selected_mode
      sys.stdout.write("currently_selected_mode: " + str(currently_selected_mode) + "\n")

      if crc_filter_enabled:
        if crc_filter_type == "VC":
          window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_VC)
          if currently_selected_mode not in form_gui.combo_modem_prod_modes_beacon_VC:
            default_beacon_mode = form_gui.osmod.getDefaultBeaconMode("VC")

        elif crc_filter_type == "VCE":
          window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_VCE)
          if currently_selected_mode not in form_gui.combo_modem_prod_modes_beacon_VCE:
            default_beacon_mode = form_gui.osmod.getDefaultBeaconMode("VCE")

        window['combo_main_modem_prod_modes'].update(default_beacon_mode)
        form_gui.osmod.setInitializationBlock(default_beacon_mode)

      elif timer_interval == "5 Minutes":
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_5_minutes)
        window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_beacon_5_minutes[5])
      elif timer_interval == "10 Minutes":
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_10_minutes)
        window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_beacon_10_minutes[5])
      elif timer_interval == "15 Minutes":
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_15_minutes)
        window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_beacon_15_minutes[5])
      elif timer_interval == "30 Minutes":
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_30_minutes)
        window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_beacon_30_minutes[5])
      elif timer_interval == "45 Minutes":
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_45_minutes)
        window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_beacon_45_minutes[5])
      elif timer_interval == "1 Hour":
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_1_hour)
        window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_beacon_1_hour[5])
      elif timer_interval == "2 Hours":
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_2_hours)
        window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_beacon_2_hours[5])
      else:
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_beacon_5_minutes)
        window['combo_main_modem_prod_modes'].update(form_gui.combo_modem_prod_modes_beacon_5_minutes[5])

    except:
      sys.stdout.write("Exception in updateBeaconModes: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_cb_enable_beacon_mode(self, window, values, form_gui):
    sys.stdout.write("event_cb_enable_beacon_mode\n")

    try:

      enabled = form_gui.window['cb_enable_beacon_mode'].get()
      if enabled:
        sys.stdout.write("enabled\n")

        self.beacon_trigger_counter = 0

        form_gui.window['cb_enable_crc_filter'].update(True)

        timer_interval = form_gui.window['combo_settings_beacon_timer_interval'].get()
        self.updateBeaconModes(timer_interval, window, form_gui)

        form_gui.window['cb_time_sync_queue_msg'].update(disabled = True)
        form_gui.window['cb_time_sync_queue_msg'].update(False)

        form_gui.window['cb_enable_multi_section_message'].update(False)
        form_gui.window['cb_enable_multi_section_message'].update(disabled = True)
        form_gui.osmod.setTimeSyncMultiSection(False)
        form_gui.osmod.setTxTimeSyncRemainder("")

        self.updateEOMCallsignCheckbox(window, values, form_gui, False)

        window['combo_searchspan_selector'].update(values=form_gui.combo_searchspan_selector_beacon)
        window['combo_searchspan_selector'].update(form_gui.combo_searchspan_selector_beacon[2])

        form_gui.window['cb_enable_automatic_mode_detection'].update(True)

        form_gui.osmod.setDecoderRunning(False)
        kernel_action = ocn.KERNEL_RX_STOP
        form_gui.osmod.sonic.pushKernelQueue(kernel_action)
        form_gui.osmod.sonic.send_threaded(window, values, form_gui)

        if timer_interval != "--Off--":
          self.beacon_trigger_time = self.getNextTimeIncrementBeacon(window, values, form_gui)
        #sys.stdout.write("next_interval - sync_trigger_time: " + str(self.sync_trigger_time) + "\n")

        form_gui.window['btn_8pskdecoder'].update(disabled = True)
        form_gui.window['btn_stop8pskdecoder'].update(disabled = True)
        form_gui.window['btn_txrx_c_code_2'].update(disabled = True)
        form_gui.window['btn_init_test'].update(disabled = True)
        #form_gui.window['btn_stop_tx'].update(disabled = True)
      else:
        sys.stdout.write("disabled\n")
        self.beacon_trigger_time = None
        form_gui.window['btn_8pskdecoder'].update(disabled = False)
        form_gui.window['btn_stop8pskdecoder'].update(disabled = False)
        form_gui.window['btn_txrx_c_code_2'].update(disabled = False)
        form_gui.window['btn_init_test'].update(disabled = False)
        form_gui.window['btn_stop_tx'].update(disabled = False)

      form_gui.window['cb_enable_squelch_rx_processing'].update(False)
      form_gui.window['cb_enable_sync_rx_processing_timing'].update(False)
      form_gui.window['cb_enable_osmod_net'].update(False)
      form_gui.net_callback_redirect = form_gui.NetCallbackRedirectNull
      form_gui.window['tab_main_phase_charts2'].update(disabled=True)
      window['combo_max_message_length'].update(disabled = True)
      #self.beacon_trigger_time = self.getNextTimeIncrementBeacon(window, values, form_gui)
    except:
      sys.stdout.write("Exception in event_cb_enable_beacon_mode: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def updateEOMCallsignCheckbox(self, window, values, form_gui, enable):
    sys.stdout.write("updateEOMCallsignCheckbox\n")
    try:
      if enable and form_gui.osmod.getTimeSyncMultiSection():
        form_gui.window['cb_enable_eom_callsign'].update(True)
        form_gui.window['cb_enable_eom_callsign'].update(disabled = True)
      else:
        form_gui.window['cb_enable_eom_callsign'].update(False)
        form_gui.window['cb_enable_eom_callsign'].update(disabled = False)
    except:
      sys.stdout.write("Exception in updateEOMCallsignCheckbox: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_enable_sync_rx_processing_timing(self, window, values, form_gui):
    sys.stdout.write("event_enable_sync_rx_processing_timing\n")

    try:
      timer_interval = form_gui.window['option_syncmsg_timer_interval'].get()
      self.updateTimeSyncModes(timer_interval, window, form_gui)

      form_gui.window['cb_enable_squelch_rx_processing'].update(False)
      form_gui.window['cb_enable_beacon_mode'].update(False)
      form_gui.window['cb_enable_osmod_net'].update(False)
      form_gui.net_callback_redirect = form_gui.NetCallbackRedirectNull
      form_gui.window['tab_main_phase_charts2'].update(disabled=True)
      window['combo_max_message_length'].update(disabled = True)

      enabled = form_gui.window['cb_enable_sync_rx_processing_timing'].get()
      if enabled:
        sys.stdout.write("enabled\n")

        form_gui.window['cb_time_sync_queue_msg'].update(disabled = False)
        form_gui.window['cb_time_sync_queue_msg'].update(False)

        form_gui.window['cb_enable_multi_section_message'].update(True)
        form_gui.window['cb_enable_multi_section_message'].update(disabled = False)
        form_gui.osmod.setTimeSyncMultiSection(True)

        self.updateEOMCallsignCheckbox(window, values, form_gui, True)

        form_gui.window['cb_enable_crc_filter'].update(True)

        self.updateModeSelections(window, form_gui)

        window['combo_searchspan_selector'].update(values=form_gui.combo_searchspan_selector_timesync)
        window['combo_searchspan_selector'].update(form_gui.combo_searchspan_selector_timesync[2])

        form_gui.window['cb_enable_automatic_mode_detection'].update(True)

        form_gui.osmod.setDecoderRunning(False)
        kernel_action = ocn.KERNEL_RX_STOP
        form_gui.osmod.sonic.pushKernelQueue(kernel_action)
        form_gui.osmod.sonic.send_threaded(window, values, form_gui)

        if timer_interval != "--Off--":
          self.sync_trigger_time = self.getNextTimeIncrementSync(window, values, form_gui)
        sys.stdout.write("next_interval - sync_trigger_time: " + str(self.sync_trigger_time) + "\n")

        form_gui.window['btn_8pskdecoder'].update(disabled = True)
        form_gui.window['btn_stop8pskdecoder'].update(disabled = True)
        form_gui.window['btn_txrx_c_code_2'].update(disabled = True)
        form_gui.window['btn_init_test'].update(disabled = True)
        #form_gui.window['btn_stop_tx'].update(disabled = True)

        #self.beacon_trigger_time = None

      else:
        sys.stdout.write("disabled\n")
        self.sync_trigger_time = None
        form_gui.window['btn_8pskdecoder'].update(disabled = False)
        form_gui.window['btn_stop8pskdecoder'].update(disabled = False)
        form_gui.window['btn_txrx_c_code_2'].update(disabled = False)
        form_gui.window['btn_init_test'].update(disabled = False)
        form_gui.window['btn_stop_tx'].update(disabled = False)
    except:
      sys.stdout.write("Exception in event_enable_sync_rx_processing_timing: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def event_combo_lds_converge_options(self, window, values, form_gui):
    sys.stdout.write("event_combo_lds_converge_options\n")
    combo_value = form_gui.window['combo_lds_converge_options'].get()
    form_gui.osmod.converge_options_lds = combo_value
    sys.stdout.write("combo_value: " + str(combo_value) + "\n")


  def event_cb_enable_crc_filter(self, window, values, form_gui):
    sys.stdout.write("event_cb_enable_crc_filter\n")
    
    self.updateModeSelections(window, form_gui)


  def event_combo_crc_filter_types(self, window, values, form_gui):
    sys.stdout.write("event_combo_crc_filter_types\n")
    
    self.updateModeSelections(window, form_gui)


  def updateModeSelections(self, window, form_gui):
    try:

      beacon_enabled = form_gui.window['cb_enable_beacon_mode'].get()
      timesync_enabled = form_gui.window['cb_enable_sync_rx_processing_timing'].get()
      squelch_enabled = form_gui.window['cb_enable_squelch_rx_processing'].get()

      if squelch_enabled:
        self.updateSquelchModes(window, form_gui)
      elif beacon_enabled:
        timer_interval = form_gui.window['combo_settings_beacon_timer_interval'].get()
        self.updateBeaconModes(timer_interval, window, form_gui)
      elif timesync_enabled:
        timer_interval = form_gui.window['option_syncmsg_timer_interval'].get()
        self.updateTimeSyncModes(timer_interval, window, form_gui)

    except:
      sys.stdout.write("Exception in updateModeSelections: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def updateSquelchModes(self, window, form_gui):

    try:
      crc_filter_enabled = window['cb_enable_crc_filter'].get()
      crc_filter_type    = window['combo_crc_filter_types'].get()

      currently_selected_mode = window['combo_main_modem_prod_modes'].get()
      default_squelch_mode = currently_selected_mode
      sys.stdout.write("currently_selected_mode: " + str(currently_selected_mode) + "\n")

      if crc_filter_enabled:
        if crc_filter_type == "VC":
          window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_squelch_VC)
          if currently_selected_mode not in form_gui.combo_modem_prod_modes_squelch_VC:
            default_squelch_mode = form_gui.osmod.getDefaultSquelchMode("VC")

        elif crc_filter_type == "VCE":
          window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_squelch_VCE)
          if currently_selected_mode not in form_gui.combo_modem_prod_modes_squelch_VCE:
            default_squelch_mode = form_gui.osmod.getDefaultSquelchMode("VCE")

        elif crc_filter_type == "CRC":
          window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes)
          if currently_selected_mode not in form_gui.combo_modem_prod_modes:
            default_squelch_mode = form_gui.osmod.getDefaultSquelchMode("CRC")

        elif crc_filter_type == "Non-CRC":
          window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes_squelch_NonCRC)
          if currently_selected_mode not in form_gui.combo_modem_prod_modes_squelch_NonCRC:
            default_squelch_mode = form_gui.osmod.getDefaultSquelchMode("Non-CRC")


        window['combo_main_modem_prod_modes'].update(default_squelch_mode)
        form_gui.osmod.setInitializationBlock(default_squelch_mode)

      else:
        window['combo_main_modem_prod_modes'].update(values=form_gui.combo_modem_prod_modes)
        default_squelch_mode = form_gui.osmod.getDefaultSquelchMode("")
        window['combo_main_modem_prod_modes'].update(default_squelch_mode)
        form_gui.osmod.setInitializationBlock(default_squelch_mode)

    except:
      sys.stdout.write("Exception in updateSquelchModes: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_enable_squelch_rx_processing(self, window, values, form_gui):
    sys.stdout.write("event_enable_squelch_rx_processing\n")

    enabled = form_gui.window['cb_enable_squelch_rx_processing'].get()
    if enabled:
      form_gui.window['cb_time_sync_queue_msg'].update(disabled = True)
      form_gui.window['cb_time_sync_queue_msg'].update(False)

      form_gui.window['cb_enable_multi_section_message'].update(False)
      form_gui.window['cb_enable_multi_section_message'].update(disabled = True)
      form_gui.osmod.setTimeSyncMultiSection(False)
      form_gui.osmod.setTxTimeSyncRemainder("")

      self.updateEOMCallsignCheckbox(window, values, form_gui, False)

      window['combo_searchspan_selector'].update(values=form_gui.combo_searchspan_selector_squelch)
      window['combo_searchspan_selector'].update(form_gui.combo_searchspan_selector_squelch[0])
      #form_gui.window['cb_enable_crc_filter'].update(False)

      #self.updateModeSelections(window, form_gui)
      form_gui.window['cb_enable_crc_filter'].update(False)

      self.updateSquelchModes(window, form_gui)

      form_gui.window['cb_enable_sync_rx_processing_timing'].update(False)
      form_gui.window['cb_enable_beacon_mode'].update(False)
      form_gui.window['cb_enable_osmod_net'].update(False)
      form_gui.net_callback_redirect = form_gui.NetCallbackRedirectNull

    form_gui.window['tab_main_phase_charts2'].update(disabled=True)

    #window['combo_max_message_length'].update(disabled = False)

    self.beacon_trigger_time = None
    self.sync_trigger_time = None
    form_gui.window['beacon_clock'].update("--:--:--")

    form_gui.window['btn_8pskdecoder'].update(disabled = False)
    form_gui.window['btn_stop8pskdecoder'].update(disabled = False)
    form_gui.window['btn_txrx_c_code_2'].update(disabled = False)
    form_gui.window['btn_init_test'].update(disabled = False)
    form_gui.window['btn_stop_tx'].update(disabled = False)


  def event_overridecostasloop(self, window, values, form_gui):
    sys.stdout.write("event_overridecostasloop\n")
    mode = values['combo_main_modem_modes']

    if values['cb_override_costasloop'] == False and form_gui.window['in_costasloop_dampingfactor'].get().strip()=='':
      form_gui.window['in_costasloop_dampingfactor'].update(str(form_gui.osmod.getInitBlockParam(mode, 'parameters')[6]))
      form_gui.window['in_costasloop_loopbandwidth'].update(str(form_gui.osmod.getInitBlockParam(mode, 'parameters')[7]))
      form_gui.window['in_costasloop_K1'].update(str(form_gui.osmod.getInitBlockParam(mode, 'parameters')[8]))
      form_gui.window['in_costasloop_K2'].update(str(form_gui.osmod.getInitBlockParam(mode, 'parameters')[9]))


  def event_plotsplinechart(self, window, values, form_gui):
    sys.stdout.write("event_plotsplinechart\n")
    try:
      scaling_params = form_gui.osmod.analysis.calcScaling(form_gui.osmod.analysis.previous_plotted_data, [860, 420], False)
      #form_gui.osmod.analysis.drawSplineChart(form_gui.osmod.analysis.previous_plotted_data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', True, scaling_params)
      form_gui.osmod.analysis.drawSplineChart(form_gui.osmod.analysis.previous_plotted_data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', False, scaling_params)
      #form_gui.osmod.analysis.drawSplineChart(form_gui.osmod.analysis.previous_plotted_data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', True, scaling_params)
    except:
      sys.stdout.write("Exception in event_plotsplinechart: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

  def event_plotpulsetraintype(self, window, values, form_gui):
    sys.stdout.write("event_plotpulsetraintype\n")

    try:
      chart_type = values['combo_plotpulsetraintype']
      if chart_type == 'Refresh':
        chart_names = form_gui.osmod.detector.getSavedDataNames()
        chart_names = ['Refresh'] + chart_names
        sys.stdout.write("chart_names: " + str(chart_names) + "\n")
        form_gui.window['combo_plotpulsetraintype'].update(values=chart_names)
        form_gui.window['combo_plotpulsetraintype'].update(chart_names[0])

    except:
      sys.stdout.write("Exception in event_plotpulsetraintype: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_plotpulsetrainchart(self, window, values, form_gui):
    sys.stdout.write("event_plotpulsetrainchart\n")
    try:
      #chart_names = form_gui.osmod.detector.getSavedDataNames()
      #sys.stdout.write("chart_names: " + str(chart_names) + "\n")

      chart_type = values['combo_plotpulsetraintype']
      if chart_type != 'Refresh':
        sys.stdout.write("plotting: " + str(chart_type) + "\n")
        data = form_gui.osmod.detector.dict_saved_data[chart_type]
        form_gui.osmod.analysis.previous_plotted_data = data
        form_gui.osmod.analysis.drawPulseTrainCharts(data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'chart_type', 'black', True, False, [])
        #scaling_params = form_gui.osmod.analysis.calcScaling(data, [860, 420], True)
        #form_gui.osmod.analysis.drawPulseTrainCharts(data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', True, False, scaling_params)


      """
      chart_type = values['combo_plotpulsetraintype']
      if chart_type == 'Smoothed Signal':
        sys.stdout.write("plotting smoothed signal\n")
        data = form_gui.osmod.detector.dict_saved_data['smoothed signal']
        form_gui.osmod.analysis.previous_plotted_data = data
        form_gui.osmod.analysis.drawPulseTrainCharts(data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', True, False, [])
      elif chart_type == 'Block Offsets':
        sys.stdout.write("plotting block offsets\n")
        data = form_gui.osmod.detector.dict_saved_data['block offsets']
        form_gui.osmod.analysis.previous_plotted_data = data
        form_gui.osmod.analysis.drawPulseTrainCharts(data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', False, False, [])
      elif chart_type == 'Block Offsets Half':
        sys.stdout.write("plotting block offsets\n")
        data = form_gui.osmod.detector.dict_saved_data['block offsets half']
        form_gui.osmod.analysis.previous_plotted_data = data
        form_gui.osmod.analysis.drawPulseTrainCharts(data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', False, False, [])
      elif chart_type == 'Block Offsets Fourth':
        sys.stdout.write("plotting block offsets\n")
        data = form_gui.osmod.detector.dict_saved_data['block offsets fourth']
        form_gui.osmod.analysis.previous_plotted_data = data
        form_gui.osmod.analysis.drawPulseTrainCharts(data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', False, False, [])
      elif chart_type == 'Block Offsets Fourth b':
        sys.stdout.write("plotting block offsets\n")
        data = form_gui.osmod.detector.dict_saved_data['block offsets fourth b']
        form_gui.osmod.analysis.previous_plotted_data = data
        form_gui.osmod.analysis.drawPulseTrainCharts(data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', False, False, [])
      elif chart_type == 'Interpolated Pulse Offsets':
        sys.stdout.write("plotting block offsets\n")
        data = form_gui.osmod.detector.dict_saved_data['interpolated pulse offsets']
        form_gui.osmod.analysis.previous_plotted_data = data
        form_gui.osmod.analysis.drawPulseTrainCharts(data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', False, False, [])
      elif chart_type == 'Dominant Series 1':
        sys.stdout.write("plotting Dominant Series 1\n")
        data = form_gui.osmod.detector.dict_saved_data['dominant series 1']
        form_gui.osmod.analysis.previous_plotted_data = data
        form_gui.osmod.analysis.drawPulseTrainCharts(data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', False, False, [])
      else:
        sys.stdout.write("plot default\n")
        data = [0,1,2,3,4,5,6,7,8,9,10]
        form_gui.osmod.analysis.previous_plotted_data = data
        scaling_params = form_gui.osmod.analysis.calcScaling(data, [860, 420], True)
        #form_gui.osmod.analysis.drawPulseTrainCharts(data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', True, True, scaling_params)
        form_gui.osmod.analysis.drawPulseTrainCharts(data, 'pulse train', window, form_gui, 'graph_pulsetraindata1', 'my chart', 'black', True, False, scaling_params)
      """

    except:
      sys.stdout.write("Exception in event_plotpulsetrainchart: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_erasechart(self, window, values, form_gui):
    sys.stdout.write("event_erasechart\n")
    graph = window['graph_pulsetraindata1']
    graph.erase()



  def event_tbl_callsign_locator(self, window, values, form_gui):
    sys.stdout.write("event_tbl_callsign_locator\n")
    try:    
      row = form_gui.window['tbl_callsign_locator'].get()[0]

      sys.stdout.write("selected row: " + str(row) + "\n")

      if form_gui.osmod.received_data_table_callsign != None:
        data = form_gui.osmod.received_data_table_callsign[row]
        sys.stdout.write("selected row: " + str(data) + "\n")

        sender_callsign = data[0]
        msg_ids = form_gui.osmod.messages_by_callsign[sender_callsign]
        sys.stdout.write("msg_ids: " + str(msg_ids) + "\n")
        form_gui.window['ml_txrx_recvtext'].update('')
        form_gui.window['ml_txrx_recvtext'].print("        callsign: " + str(data[0]), end="", text_color='black', background_color = 'white')
        form_gui.window['ml_txrx_recvtext'].print("\n", end="", text_color='black', background_color = 'white')

        for count in range(0, len(msg_ids)):
          msg_id = msg_ids[count]
          timestamp = form_gui.osmod.all_messages[str(msg_id) + "_Timestamp"]
          form_gui.window['ml_txrx_recvtext'].print("+++++++++++++++++ ", end="", text_color='black', background_color = 'white')
          form_gui.window['ml_txrx_recvtext'].print(str(timestamp), end="", text_color='black', background_color = 'white')
          form_gui.window['ml_txrx_recvtext'].print(" +++++++++++++++++\n", end="", text_color='black', background_color = 'white')
          form_gui.osmod.displayReceivedMessage(form_gui.osmod.all_messages[str(msg_id)], False, False, True)

    except:
      sys.stdout.write("Exception in event_tbl_callsign_locator: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_ml_txrx_sendtext(self, window, values, form_gui):
    sys.stdout.write("event_ml_txrx_sendtext\n")

    form_gui.window['cb_use_preset_message'].update(False)
    form_gui.window['cb_time_sync_queue_msg'].update(False)





  def event_cb_time_sync_queue_msg(self, window, values, form_gui):
    sys.stdout.write("event_cb_time_sync_queue_msg\n")

    enabled = form_gui.window['cb_time_sync_queue_msg'].get()
    if enabled and form_gui.osmod.getTimeSyncMultiSection():
      send_text = form_gui.window['ml_txrx_sendtext'].get()
      if send_text != "":
        form_gui.window['text_multi_frame_remainder'].update(form_gui.osmod.modulation_object.translateOutbound(send_text.strip()) + form_gui.osmod.modulation_object.getTranslatedCallsign())
    else:
      form_gui.window['text_multi_frame_remainder'].update("")

  def event_tbl_frequency_mode_message(self, window, values, form_gui):
    sys.stdout.write("event_tbl_frequency_mode_message\n")
    try:    
      row = form_gui.window['tbl_frequency_mode_message'].get()[0]

      sys.stdout.write("selected row: " + str(row) + "\n")

      if form_gui.osmod.received_data_table != None:
        data = form_gui.osmod.received_data_table[row]
        sys.stdout.write("selected row: " + str(data) + "\n")
        frequency_mode = data[0] + "_" + data[1]

        msg_ids = form_gui.osmod.messages_by_frequency[frequency_mode]

        sys.stdout.write("msg_ids: " + str(msg_ids) + "\n")

        form_gui.window['ml_txrx_recvtext'].update('')

        #form_gui.window['ml_txrx_recvtext'].print("+++++++++++++++++ ", end="", text_color='black', background_color = 'white')
        form_gui.window['ml_txrx_recvtext'].print(".       frequency: " + str(data[0]) + "  Mode: " + str(data[1]), end="", text_color='black', background_color = 'white')
        form_gui.window['ml_txrx_recvtext'].print("\n", end="", text_color='black', background_color = 'white')

        for count in range(0, len(msg_ids)):
          msg_id = msg_ids[count]
          timestamp = form_gui.osmod.all_messages[str(msg_id) + "_Timestamp"]
          form_gui.window['ml_txrx_recvtext'].print("+++++++++++++++++ ", end="", text_color='black', background_color = 'white')
          form_gui.window['ml_txrx_recvtext'].print(str(timestamp), end="", text_color='black', background_color = 'white')
          form_gui.window['ml_txrx_recvtext'].print(" +++++++++++++++++\n", end="", text_color='black', background_color = 'white')
          form_gui.osmod.displayReceivedMessage(form_gui.osmod.all_messages[str(msg_id)], False, False, True)


    except:
      sys.stdout.write("Exception in event_plotpulsetrainchart: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_sliderfrequency(self, window, values, form_gui):
    sys.stdout.write("event_sliderfrequency\n")

    fixed_increments_enabled_40 = form_gui.window['cb_frequency_slider_resolution'].get()
    fixed_increments_enabled_10 = form_gui.window['cb_frequency_slider_resolution_10hz'].get()



    inc_amount = 1
    if fixed_increments_enabled_40:
      inc_amount = 40
    if fixed_increments_enabled_10:
      inc_amount = 10

    #  new_value = int(round(values['slider_frequency'] / 40) * 40)
    #elif fixed_increments_enabled_10:
    #  new_value = int(round(values['slider_frequency'] / 10) * 10)
    if fixed_increments_enabled_40 or fixed_increments_enabled_10:
    #if fixed_increments_enabled:
      new_value = values['slider_frequency']
      if new_value == form_gui.osmod.center_frequency + 1:
        new_value = form_gui.osmod.center_frequency + inc_amount
      elif new_value == form_gui.osmod.center_frequency - 1:
        new_value = form_gui.osmod.center_frequency - inc_amount
      else:
        new_value = int(round(values['slider_frequency'] / inc_amount) * inc_amount)
      form_gui.window['slider_frequency'].update(new_value)
      #form_gui.window['slider_frequency'].refresh()
    else:
      new_value = values['slider_frequency']

    center_frequency = new_value 
    separation_override = values['slider_carrier_separation']
    form_gui.osmod.setCenterFrequency(center_frequency)
    form_gui.osmod.calcCarrierFrequencies(center_frequency, separation_override)
    form_gui.osmod.setCenterFrequency(center_frequency)

    #check if rotation tables are loaded and frequency is available...
    #if form_gui.osmod.dictionary.etc
    #form_gui.window['cb_override_extrapolate'].update(disabled = False)


  def event_plotresults(self, window, values, form_gui):
    sys.stdout.write("event_plotresults\n")
    data = form_gui.osmod.analysis.readDataFromFile()

    chart_type = values['option_analysis_chart_types']

    #form_gui.osmod.modulation_object.drawDotPlotCharts(data, chart_type, window, values, form_gui)
    form_gui.osmod.analysis.drawDotPlotCharts(data, chart_type, window, values, form_gui)

  def event_savedotplotsubset(self, window, values, form_gui):
    sys.stdout.write("event_savedotplotsubset\n")
    try:
      form_gui.osmod.analysis.writeDataToFile2(form_gui.osmod.analysis.dot_plot_subset, "subset.csv", 'a')
    except:
      sys.stdout.write("Exception in event_savedotplotsubset: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_analysisaddmatchtable(self, window, values, form_gui):
    sys.stdout.write("event_analysisaddmatchtable\n")
    try:
      mode_to_match = window['combo_analysis_modes'].get()
      form_gui.osmod.analysis.match_table.append('-')
      index = len(form_gui.osmod.analysis.match_table) - 1
      form_gui.osmod.analysis.match_table[index] = mode_to_match
      form_gui.window['text_analysisfilter1values'].update(str(form_gui.osmod.analysis.match_table))

    except:
      sys.stdout.write("Exception in event_analysisaddmatchtable: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_analysisclearmatchtable(self, window, values, form_gui):
    sys.stdout.write("event_analysisclearmatchtable\n")
    try:
      form_gui.osmod.analysis.match_table = []
      form_gui.window['text_analysisfilter1values'].update(str(form_gui.osmod.analysis.match_table))
    except:
      sys.stdout.write("Exception in event_analysisclearmatchtable: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")




  def event_plotsimulation(self, window, values, form_gui):
    sys.stdout.write("event_plotsimulation\n")

    chart_type = values['option_simulator_chart_types']
    form_gui.osmod.simulator.drawSimulation(chart_type, window, values, form_gui)

  """
  def event_loadandprocesssampledsignal(self, window, values, form_gui):
    sys.stdout.write("event_loadandprocesssampledsignal\n")
    sampled_signal_name = form_gui.window['in_sampledsignalname'].get()
    audio_array = form_gui.osmod.modulation_object.readFileWav(sampled_signal_name)
    fft_frequency = 1382
    separation_override = values['slider_carrier_separation']
    frequency = form_gui.osmod.calcCarrierFrequenciesFromFFT(fft_frequency, separation_override)
    form_gui.osmod.decoder_callback(audio_array, frequency)
  """

  def event_slidersignalsquelch(self, window, values, form_gui):
    sys.stdout.write("event_slidersignalsquelch\n")
    new_squelch = values['slider_signal_squelch']
    form_gui.osmod.setSignalSquelch(new_squelch)

  def event_slidersignalsquelchreset(self, window, values, form_gui):
    sys.stdout.write("event_slidersignalsquelchreset\n")
    new_squelch = values['slider_signal_squelch_reset']
    form_gui.osmod.setSignalSquelchReset(new_squelch)


  def event_frequencysliderresolution_10hz(self, window, values, form_gui):
    sys.stdout.write("event_frequencysliderresolution_10hz\n")
    form_gui.window['cb_frequency_slider_resolution'].update(False)



  def event_frequencysliderresolution(self, window, values, form_gui):
    sys.stdout.write("event_frequencysliderresolution\n")
    form_gui.window['cb_frequency_slider_resolution_10hz'].update(False)

    fixed_increments_enabled_40 = form_gui.window['cb_frequency_slider_resolution'].get()
    fixed_increments_enabled_10 = form_gui.window['cb_frequency_slider_resolution_10hz'].get()

    if fixed_increments_enabled_40:
      new_value = int(round(values['slider_frequency'] / 40) * 40)
    elif fixed_increments_enabled_10:
      new_value = int(round(values['slider_frequency'] / 10) * 10)
    if fixed_increments_enabled_40 or fixed_increments_enabled_10:
      form_gui.window['slider_frequency'].update(value=new_value)
      center_frequency = new_value 
      separation_override = values['slider_carrier_separation']
      form_gui.osmod.setCenterFrequency(center_frequency)
      form_gui.osmod.calcCarrierFrequencies(center_frequency, separation_override)


  def event_codeoptions(self, window, values, form_gui):
    sys.stdout.write("event_codeoptions\n")
    temp = values['combo_code_options']
    if temp == 'compiled c':
      form_gui.osmod.use_compiled_c_code = True
      sys.stdout.write("setting for compiled C code\n")
    else:
      form_gui.osmod.use_compiled_c_code = False
      sys.stdout.write("setting for interpreted python code\n")
    sys.stdout.write("code option: " + form_gui.osmod.code_option + "\n")


  def getPresetMessageText(self, window, values, form_gui):
    sys.stdout.write("getPresetMessageText\n")

    text_num = values['combo_text_options'].split(':')[0]

    """ convert text to bits"""
    text_examples = [0] * 16
    text_examples[0]  = " cq wh6ggo "
    text_examples[1]  = " cqcqcqcqcqcq wh6ggo "
    text_examples[2]  = " cqcqcqcqcqcqcqcqcqcqcq wh6ggo "
    text_examples[3]  = " peter piper picked a peck of pickled peppercorn "
    text_examples[4]  = "jack be nimble jack be quick jack jump over the candlestick"
    text_examples[5]  = "row row row your boat gently down the stream merrily merrily merrily merrily life is but a dream"
    text_examples[6]  = "hickory dickory dock the mouse ran up the clock the clock struch one the mouse ran down hickory dicory dock"
    text_examples[7]  = "its raining its pouring the old man is snoring he bumped his head and went to bed and he couldnt get up in the morning"
    text_examples[8]  = "jack and jill went up the hill to fetch a pail of water jack fell down and broke his crown and jill came tumbling after"
    text_examples[9]  = "humpty dumpty dat on a wall humpty dumpty had a great fall all the kings forses and all the kings men coudnt put humpty together again"
    text_examples[10]  = "a wise old owl sat in an oak the more he heard the less he spoke the less he spoke the more he heard why arent we all like that wise old bird"
    text_examples[11]  = "hey diddle diddle the cat and the fiddle the cow jumped over the moon the little dog laughed to see such fun and the dish ran away with the spoon"
    text_examples[12]  = "baa baa black sheep have you any wool yes sir yes sir three bags full one for the master and one for the dame and one for the little boy who lives down the lane"
    text_examples[13] = "twinkle twinkle little bat how i wonder what youre at up above the world you fly like a tea tray in the sky twinkle twinkle little bat how i wonder what youre at"
    text_examples[14] = "i can read on a boat i can read with a goat i can read on a train i can read in the rain i can read with a fox i can read in a box i can read with a mouse i can read in a house i can read here or there i can read anywhere"
    text_examples[15] = "the queen of hearts she made some tarts all on a summers day the knave of hearts he stole the tarts and took them clean away the king of hearts called for the tarts and beat the knave full sore the knave of hearts brought back the tarts and vowed hed steal no more"

    return text_examples[int(text_num)]


  def getTxSendText(self, window, values, form_gui):
    sys.stdout.write("getTxSendText\n")
    use_preset_message = form_gui.window['cb_use_preset_message'].get()
    if use_preset_message:
      send_text = self.getPresetMessageText(window, values, form_gui)
    else:
      send_text = form_gui.window['ml_txrx_sendtext'].get()
    return send_text



  """
  def event_txrx(self, window, values, form_gui):
    sys.stdout.write("event_txrx\n")

    use_hifi_tx = form_gui.window['cb_enable_hifi_output_sampling'].get()

    form_gui.window['cb_use_prod_modes'].update(True)
    
    mode = self.getRealMode(window, values, form_gui)

    form_gui.osmod.test_counter = form_gui.osmod.test_counter + 1
    form_gui.window['text_sequential_test_counter'].update(str(form_gui.osmod.test_counter))

    #test = OsmodTest(form_gui.osmod, window)
    noise = values['btn_slider_awgn']
    text_num = values['combo_text_options'].split(':')[0]
    chunk_num = values['combo_chunk_options'].split(':')[0]
    amplitude = values['slider_amplitude']
    carrier_separation_override = values['slider_carrier_separation']
    #form_gui.osmod.writeModeToCache(mode, form_gui, values)

    send_text = self.getTxSendText(window, values, form_gui)
    sys.stdout.write("send_text: " + str(send_text) + " \n")


    sample_rate = form_gui.osmod.getParam(mode, 'sample_rate')
    block_size  = form_gui.osmod.getParam(mode, 'symbol_block_size')

    #switch to hi-fi / 48khZ for tx block creation only
    if use_hifi_tx:
      form_gui.window['cb_enable_sample_rate_override'].update(True)
      form_gui.window['cb_override_blocksize'].update(True)
      form_gui.window['in_sample_rate_override'].update(sample_rate * 6)
      form_gui.window['in_symbol_block_size'].update(block_size * 6)
      form_gui.osmod.sample_rate = sample_rate
      form_gui.osmod.symbol_block_size  = block_size


    form_gui.osmod.setInitializationBlock(mode)

    txblocks = form_gui.osmod.createTxBlocks(mode, values, noise, text_num, carrier_separation_override, amplitude, False, send_text)

    # switch back to low-fi

    form_gui.window['cb_enable_sample_rate_override'].update(False)
    form_gui.window['cb_override_blocksize'].update(False)
    form_gui.window['in_sample_rate_override'].update(sample_rate)
    form_gui.window['in_symbol_block_size'].update(block_size)

    #form_gui.osmod.setInitializationBlock(mode)

    #form_gui.window['cb_use_prod_modes'].update(True)
    form_gui.osmod.startTimer('init')
    #mode = values['combo_main_modem_modes']
    form_gui.osmod.startDecoder(mode, window, values)


    form_gui.osmod.startEncoder(values, "HELLO!", "8psk", True, txblocks)

  """




  def event_initostream(self, window, values, form_gui):
    sys.stdout.write("event_initostream\n")
    try:
      sample_rate = 44100
      bandwidth = 1000
      symbols = 32
      freq_sep = bandwidth/symbols
      tone_sep = int(np.ceil(sample_rate/freq_sep))
      form_gui.osmod.initOutputStream(values, sample_rate, tone_sep)
    except:
      sys.stdout.write("Exception in event_initostream: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def event_exit_receive(self, values):

    try:
      sys.stdout.write("IN event_exit_receive\n")

    except:
      sys.stdout.write("Exception in event_exit_receive: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")
      
    return()




  dispatch = {
      'btn_init_ostream' : event_initostream,
      'btn_init_test'    : event_inittest,
      #'btn_txrx'         : event_txrx,
      'btn_canvasdrawplotwaveform' : event_canvasdrawplotwaveform,
      'btn_8pskdecoder'  : event_8pskdecoder,
      'btn_stop8pskdecoder'  : event_stop8pskdecoder,
      'btn_testit'       : event_testit,
      'btn_testit2'       : event_testit2,
      'btn_resettestcounter' :  event_resettestcounter,
      'slider_chart1_xmag' :  event_sliderchart1xmag,
      'slider_chart1_ymag' :  event_sliderchart1xmag,
      'slider_chart2_xmag' :  event_sliderchart1xmag,
      'slider_chart2_ymag' :  event_sliderchart1xmag,
      'combo_code_options' :  event_codeoptions,
      'combo_main_modem_modes' : event_mainmodemmodes,
      'combo_main_modem_prod_modes' : event_combomainmodemprodmodes,
      'btn_save'           : event_save,
      'btn_reset'          : event_reset,
      'btn_reset_all'          : event_reset_all,
      'btn_plot_results'   : event_plotresults,
      'btn_plot_simulation'   : event_plotsimulation,
      'btn_generate_test_data'  : event_generatetestdata,
      'slider_frequency'   : event_sliderfrequency,
      'cb_override_standard48k' : event_overridestandard48k,
      'cb_override_sampling16k' : event_overridesampling16k,
      'cb_override_costasloop'  : event_overridecostasloop,
      'btn_randomstandingwaveoffset' : event_randomstandingwaveoffset,
      'combo_filter1_matchtype'  : event_filter1matchtype,
      'btn_plot_pulsetrainchart'  : event_plotpulsetrainchart,
      'btn_erasechart'            :  event_erasechart,
      'btn_plotsplinechart'            :  event_plotsplinechart,
      'combo_plotpulsetraintype'  : event_plotpulsetraintype,
      #'btn_loadandprocesssampledsignal'  : event_loadandprocesssampledsignal,
      'btn_savedotplotsubset'     : event_savedotplotsubset,
      'btn_analysisaddmatchtable' : event_analysisaddmatchtable,
      'btn_analysisclearmatchtable' : event_analysisclearmatchtable,
      'cb_frequency_slider_resolution': event_frequencysliderresolution,
      'cb_frequency_slider_resolution_10hz' : event_frequencysliderresolution_10hz,
      'slider_signal_squelch'     : event_slidersignalsquelch,
      'slider_signal_squelch_reset'     : event_slidersignalsquelchreset,
      'btn_stop_tx'               : event_stoptx,
      'slider_waterfall_hue'      : event_slider_waterfall,
      'slider_waterfall_saturation'      : event_slider_waterfall,
      'slider_waterfall_scale'      : event_slider_waterfall,
      'slider_fft_aperture'        : event_sliderfftaperture,
      'slider_low_freq_bias_filter': event_sliderlowfreqbiasfilter,
      'slider_signal_ingain'  : event_slidersignalingain,
      'slider_signal_outgain' : event_slidersignaloutgain,
      'cb_enable_block_level_resample_auto_correct' : event_enable_block_level_resample_auto_correct,
      'cb_enable_auto_correct_frequency_only' : event_enable_auto_correct_frequency_only,
      'cb_enable_sync_rx_processing_timing'   : event_enable_sync_rx_processing_timing,
      'cb_enable_squelch_rx_processing'       : event_enable_squelch_rx_processing,
      'btn_txrx_c_code'                       : event_txrx_c_code,
      'btn_txrx_c_code_2'                       : event_txrx_c_code_2,
      #'combo_select_timing_choice'            : event_combo_select_timing_choice,
      'cb_enable_beacon_mode'                 : event_cb_enable_beacon_mode,
      'combo_settings_beacon_timer_interval'  : event_combo_settings_beacon_timer_interval, 
      'btn_slider_awgn'                       : event_btn_slider_awgn,
      'slider_amplitude'                      : event_slider_amplitude,
      'slider_carrier_separation'             : event_slider_carrier_separation,
      'cb_enable_osmod_net'                   : event_cb_enable_osmod_net,
      'btn_save_modem_settings'               : event_btn_save_modem_settings,
      'tbl_frequency_mode_message'            : event_tbl_frequency_mode_message,
      'tbl_callsign_locator'                  : event_tbl_callsign_locator,
      'cb_continuous_decode'                  : event_cb_continuous_decode,
      'btn_load_solve_data'                   : event_btn_load_solve_data,
      'btn_re_decode'                         : event_btn_re_decode,
      'cb_test_show_czt_frequencies'          : event_cb_test_show_czt_frequencies,
      'ml_txrx_sendtext'                      : event_ml_txrx_sendtext,
      'option_syncmsg_timer_interval'         : event_option_syncmsg_timer_interval,
      'option_beacon_one_in_n'                : event_option_beacon_one_in_n,
      'cb_enable_crc'                         : event_cb_enable_crc,
      'cb_enable_multi_section_message'       : event_cb_enable_multi_section_message,
      'slider_signal_detect_sensitivity'      : event_slider_signal_detect_sensitivity,
      'cb_time_sync_queue_msg'                : event_cb_time_sync_queue_msg,
      'combo_crc_filter_types'                : event_combo_crc_filter_types,
      'cb_enable_crc_filter'                  : event_cb_enable_crc_filter,
      'combo_lds_converge_options'            : event_combo_lds_converge_options,

      #'add_stn'          : self.osmod.osmod_net_dispatcher.event_addstn, 


  }
  
  


def main():

  debug = db.Debug(cn.DEBUG_INFO)

  """
  try:
    os.setpriority(os.PRIO_PROCESS, 0, -10)
  except AttributeError:
    pass
  """

  """ create the main gui controls event handler """
  form_gui = FormGui(None, None)
  window = form_gui.createMainTabbedWindow('', None)
  dispatcher = ReceiveControlsProc()

  form_gui.runReceive(window, dispatcher)


  #t2 = threading.Thread(target=form_gui.runReceive, args=(window, dispatcher,))
  #t2.start()

  while True:
    if form_gui.plotQueue.empty() == False:
      sys.stdout.write("Preparing plot on main thread\n")
      tuple_data = form_gui.plotQueue.get_nowait()
      data = tuple_data[0]
      canvas_name = tuple_data[1]
      chart_name  = tuple_data[2]
      chart_color = tuple_data[3]
      erase       = tuple_data[4]

      #fig = form_gui.plotWaveCanvasPrepare(len(data), data, None)
      #form_gui.drawitQueue.put((fig, canvas_name))

      #form_gui.osmod.demodulation_object.drawPhaseCharts(data, 'phase', window, form_gui, canvas_name, chart_name, chart_color, erase)
      form_gui.osmod.analysis.drawPhaseCharts(data, 'phase', window, form_gui, canvas_name, chart_name, chart_color, erase)

    time.sleep(2)

if __name__ == '__main__':
    main()




