#!/usr/bin/env python

import time
import debug as db
import constant as cn
import osmod_constant as ocn
import sounddevice as sd
import numpy as np
#import matplotlib.pyplot as plt
import threading
import sys
import gc
import pyaudio
import ctypes

from numpy import pi
from numpy import arange, array, zeros, pi, sqrt, log2, argmin, \
    hstack, repeat, tile, dot, shape, concatenate, exp, \
    log, vectorize, empty, eye, kron, inf, full, abs, newaxis, minimum, clip, fromiter

from modulators import ModulatorPSK
from demodulators import DemodulatorPSK
from osmod_2fsk_8psk import mod_2FSK8PSK, demod_2FSK8PSK
#from osmod_2fsk_4psk import mod_2FSK4PSK, demod_2FSK4PSK
from modem_core_utils import ModemCoreUtils
from queue import Queue
from datetime import datetime, timedelta

from osmod_dictionary import PersistentData
from osmod_analysis import OsmodAnalysis
from osmod_detector import OsmodDetector
from osmod_simulations import OsmodSimulator
from osmod_interpolation import OsmodInterpolator
from osmod_test import OsmodTest
from osmod_fec import OsmodFEC

class OsmodProdParams(object):

  #mod_psk   = None
  #demod_psk = None

  debug = db.Debug(ocn.DEBUG_OSMOD_MAIN)

  def __init__(self, osmod):  
  #def __init__(self):  
    self.debug = db.Debug(ocn.DEBUG_OSMOD_MAIN)
    self.debug.info_message("__init__")
    self.osmod = osmod


    """ initialize the initialization blocks for the different modulations"""
    """ prod modes use simplified naming. full test name in the info comments"""
    self.prodmode_initialization_block = { 

        #""" I modes """
        # LB28-25600-512-2-15-I
        # LB28-16-2-15-I
        # LB28-16-2-10-I
        # LB28-3200-32-2-15-I
        # LB28-32-2-10-I
        # LB28-6400-64-2-15-I
        # LB28-320-8-2-50-N
        # LB28-240-2-2-100-N. DONE

        # LB28-256-2-15-I  
        # LB28-256-2-10-I   
        # LB28-64-2-15-I    
        # LB28-6400-64-2-15-I 
        # LB28-64-2-10-I   
        # LB28-25600-256-2-15-I   
        # LB28-25600-512-2-15-I   

        # LB28-16-2-15-I              0.35
        # LB28-6400-64-2-15-I        -1.7
        # LB28-64-2-15-I             -1.7
        # LB28-64-2-10-I             -1.7
        # LB28-128-2-10-I            -1.6
        # LB28-25600-256-2-15-I      -8
        # LB28-25600-512-2-15-I      -5
        # LB28-51200-512-2-15-I      -10
        # LB28-512-2-15-I            -3
        #"""

        'LB28-25600-256-2-15-I':  {

                    'encoder_callback'     : self.osmod.mod_2fsk8psk.encoder_8psk_callback,
                    'decoder_callback'     : self.osmod.demod_2fsk8psk.demodulate_2fsk_8psk,
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTriplet,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlist,
                    'mode_selector'        : ocn.OSMOD_MODEM_8FSK,
                    'info'                 : '0.15625 characters per second, 0.9375 bits per second',
                    'symbol_block_size'    : 25600,
                    'symbols_per_block'    : 1,  # per carrier!
                    'symbol_wave_function' : self.osmod.mod_2fsk8psk.twohundredfiftysixths_symbol_wave_function,
                    'modulation_object'    : self.osmod.mod_2fsk8psk,
                    'demodulation_object'  : self.osmod.demod_2fsk8psk,
                    'extraction_points'    : (64/256, 192/256),
                    'sample_rate'          : 8000,
                    'num_carriers'         : 2,
                    'carrier_separation'   : 15,
                    'detector_function'    : 'mode',
                    'baseband_conversion'  : 'costas_loop',
                    'phase_extraction'     : ocn.EXTRACT_INTERPOLATE,
                    'fft_filter'           : (-0.25, 5.08, -5.08, 0.25),
                    'fft_interpolate'      : (-2.97, 3.22, -3.22, 2.97),
                    'pulses_per_block'     : 256,
                    'process_debug'        : False,
                    'parameters'           : (1500, 0.742, 0.102, 10000, 2, 98, 0.403, 0.21, 0.828, 0.025),   #magic number for phase value extraction, RRC_1, RRC_2, baseband, normalization value. extract phase num waves

                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 17, 5, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 17, 5, 50),

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 



        'LB28-64-2-10-I': {
                    'encoder_callback'     : self.osmod.mod_2fsk8psk.encoder_8psk_callback,
                    'decoder_callback'     : self.osmod.demod_2fsk8psk.demodulate_2fsk_8psk,
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTriplet,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlist,
                    'mode_selector'        : ocn.OSMOD_MODEM_8FSK,
                    'info'                 : '0.625 characters per second, 3.75 bits per second',
                    'symbol_block_size'    : 12800,
                    'symbols_per_block'    : 1,  # per carrier!
                    'symbol_wave_function' : self.osmod.mod_2fsk8psk.sixtyfourths_symbol_wave_function,
                    'modulation_object'    : self.osmod.mod_2fsk8psk,
                    'demodulation_object'  : self.osmod.demod_2fsk8psk,
                    'extraction_points'    : (16/64, 48/64),
                    'sample_rate'          : 8000,
                    'num_carriers'         : 2,
                    'carrier_separation'   : 10,
                    'detector_function'    : 'mode',
                    'baseband_conversion'  : 'costas_loop',
                    'phase_extraction'     : ocn.EXTRACT_INTERPOLATE,
                    #'fft_filter'           : (-4, 4, -4, 4),
                    #'fft_interpolate'      : (-3, 2, -2, 3),
                    #'fft_filter'           : (-1.247, 1.988, -1.988, 1.247),
                    #'fft_interpolate'      : (-0.83, 2.24, -2.24, 0.83),
                    'fft_filter'           : (-1.16, 0.85, -0.85, 1.16),
                    'fft_interpolate'      : (-3.66, 2.37, -2.37, 3.66),
                    'pulses_per_block'     : 64,
                    'process_debug'        : False,
                    #'parameters'           : (600, 0.70, 0.9, 10000, 2, 98, 0.7072, 0.1, 0.1414, 0.01),   #magic number for phase value extraction, RRC_1, RRC_2, baseband, normalization value. extract phase num waves
                    'parameters'           : (600, 0.695, 0.756, 10000, 2, 98, 0.7072, 0.1, 0.1414, 0.01),   #magic number for phase value extraction, RRC_1, RRC_2, baseband, normalization value. extract phase num waves

                    #Filter carriers
                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 5, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 5, 50),
                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 6, 5, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 6, 5, 50),

                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 10, 5, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 10, 5, 50),

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 


        'LB28-16-2-15-I': {
                    'encoder_callback'     : self.osmod.mod_2fsk8psk.encoder_8psk_callback,
                    'decoder_callback'     : self.osmod.demod_2fsk8psk.demodulate_2fsk_8psk,
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTriplet,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlist,
                    'mode_selector'        : ocn.OSMOD_MODEM_8FSK,
                    'info'                 : '2.5 characters per second, 15 bits per second',
                    'symbol_block_size'    : 3200,
                    'symbols_per_block'    : 1,  # per carrier!
                    'symbol_wave_function' : self.osmod.mod_2fsk8psk.sixteenths_symbol_wave_function,
                    'modulation_object'    : self.osmod.mod_2fsk8psk,
                    'demodulation_object'  : self.osmod.demod_2fsk8psk,
                    'extraction_points'    : (4/16, 12/16),
                    'sample_rate'          : 8000,
                    'num_carriers'         : 2,
                    'carrier_separation'   : 15,
                    'detector_function'    : 'mode',
                    'baseband_conversion'  : 'costas_loop',
                    'phase_extraction'     : ocn.EXTRACT_INTERPOLATE,
                    'fft_filter'           : (-20, 16, -16, 20),
                    'fft_interpolate'      : (-3, 2, -2, 3),
                    'pulses_per_block'     : 16,
                    'process_debug'        : False,
                    'parameters'           : (600, 0.67, 0.9, 10000, 2, 98, 0.7072, 0.1, 0.1414, 0.01),

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 2, 10),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 2, 10),

        },  


        'LB28-240-N' :{ 
                    'info'                 : 'mode - based on LB28-240-2-2-100-N lo carrier must be on 100Hz boundary.  33.333 characters per second, 200 bits per second.',
                    'encoder_callback'     : self.osmod.mod_2fsk8psk.encoder_8psk_callback,
                    'decoder_callback'     : self.osmod.demod_2fsk8psk.demodulate_2fsk_8psk,
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTriplet,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlist,
                    'mode_selector'        : ocn.OSMOD_MODEM_8PSK,
                    'info'                 : '33.33 characters per second, 200 bits per second',
                    'symbol_block_size'    : 240,
                    'symbol_wave_function' : self.osmod.mod_2fsk8psk.halves_symbol_wave_function,
                    'modulation_object'    : self.osmod.mod_2fsk8psk,
                    'demodulation_object'  : self.osmod.demod_2fsk8psk,
                    'symbols_per_block'    : 1,  # per carrier!
                    'extraction_points'    : (0.0, 0.5),
                    'sample_rate'          : 8000,
                    'num_carriers'         : 2,
                    'carrier_separation'   : 100,
                    'detector_function'    : 'median',
                    'baseband_conversion'  : 'costas_loop',
                    'process_debug'        : False,
                    'phase_extraction'     : ocn.EXTRACT_NORMAL,
                    'fft_filter'           : (-20, 16, -16, 20),
                    'fft_interpolate'      : (-3, 2, -2, 3),
                    'pulses_per_block'     : 2,
                    'parameters'           : (700, 0.8, 0.6, 10000, 2, 98, 0.7072, 0.1, 0.1414, 0.01) ,  #magic number for phase value extraction, RRC_1, RRC_2, baseband, normalization value. extract phase num waves

        }, 
        


        'LB28-204800-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-204800-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.15625 characters per second, 0.9375 bits per second.',
                    'carrier_separation'    : 40,

                    'fft_filter'            : (-0.234,0.359,-0.359,0.234),
                    'fft_interpolate'       : (-0.233,0.577,-0.577,0.233),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-D', 0.202),
                    'downconvert_shift'     : 0.118, 
                    'parameters'            : (1500, 0.418, 0.969, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 



        'LB28-204800-I3' :{ 
                    'inherit_from'          : 'LB28-I3-BASE',
                    'info'                  : '0.15625 characters per second, 0.9375 bits per second.',
                    'symbol_block_size'     : 204800,
                    'pulses_per_block'      : 2048,
                    'symbol_wave_function'  : self.osmod.mod_2fsk8psk.fivehundredtwelfths_symbol_wave_function,
                    'fft_filter'            : (-0.8, 0.8, -0.8, 0.8),
                    'fft_interpolate'       : (-0.8, 0.8, -0.8, 0.8),
                    'I3_parameters'         : (0.99, 0.99, 2e-3, 'A-D', 0.619),
        }, 



        'LB28-102400-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-102400-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.15625 characters per second, 0.9375 bits per second.',
                    'carrier_separation'    : 40,

                    'fft_filter'            : (-0.459,0.487,-0.487,0.459),
                    'fft_interpolate'       : (-0.48,0.653,-0.653,0.48),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-B', 0.476),
                    'downconvert_shift'     : 0.537, 
                    'parameters'            : (1500, 0.216, 0.92, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    #'receive_pre_filter'    : ocn.RCV_PRE_FILTER_DISABLE,

        }, 



        'LB28-102400-I3-FC40' :{ 
                    'inherit_from'          : 'LB28-102400-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.15625 characters per second, 0.9375 bits per second.',
                    'carrier_separation'    : 40,

                    #'fft_filter'            : (-6.33,6.72,-6.72,6.33),
                    #'fft_interpolate'       : (-4.29,1.44,-1.44,4.29),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'D-D', 0.909),
                    #'downconvert_shift'     : 0.932, 
                    #'parameters'            : (1500, 0.042, 0.885, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-56, 20), 2, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-56, 20), 2, 40),
                    'tx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -47, 2, 40),
                    'rx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -47, 2, 40),

        }, 


        'LB28-102400-I3-FC5' :{ 
                    'inherit_from'        : 'LB28-102400-I3',
                    'info'                  : 'Filtered Carriers - 10 Hz Wide - 0.15625 characters per second, 0.9375 bits per second.',
                    'carrier_separation'    : 5,

                    'fft_filter'           : (-2.641,3.476,-3.476,2.641),
                    'fft_interpolate'      : (-2.588,0.729,-0.729,2.588),
                    'parameters'            : (1500, 0.727, 0.82, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.894),
                    'downconvert_shift'     : 0.744,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),

        }, 



        'LB28-102400-I3' :{ 
                    'inherit_from'          : 'LB28-I3-BASE',
                    'info'                  : '0.15625 characters per second, 0.9375 bits per second.',
                    'symbol_block_size'     : 102400,
                    'pulses_per_block'      : 1024,
                    'symbol_wave_function'  : self.osmod.mod_2fsk8psk.fivehundredtwelfths_symbol_wave_function,
                    'fft_filter'            : (-0.8, 0.8, -0.8, 0.8),
                    'fft_interpolate'       : (-0.8, 0.8, -0.8, 0.8),
                    'I3_parameters'         : (0.99, 0.99, 2e-3, 'A-D', 0.619),
        }, 



        'LB28-51200-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-51200-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.15625 characters per second, 0.9375 bits per second.',
                    'carrier_separation'    : 40,

                    'fft_filter'            : (-0.484,0.419,-0.419,0.484),
                    'fft_interpolate'       : (-0.416,0.178,-0.178,0.416),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-C', 0.104),
                    'downconvert_shift'     : 0.941, 
                    'parameters'            : (1500, 0.418, 0.969, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 



        'LB28-51200-I3-FC40' :{ 
                    'inherit_from'          : 'LB28-51200-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.15625 characters per second, 0.9375 bits per second.',
                    'carrier_separation'    : 40,

                    #'fft_filter'            : (-6.33,6.72,-6.72,6.33),
                    #'fft_interpolate'       : (-4.29,1.44,-1.44,4.29),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'D-D', 0.909),
                    #'downconvert_shift'     : 0.932, 
                    #'parameters'            : (1500, 0.042, 0.885, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-56, 20), 2, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-56, 20), 2, 40),
                    'tx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -47, 2, 40),
                    'rx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -47, 2, 40),

        }, 




        'LB28-51200-I3-FC5' :{ 
                    'inherit_from'        : 'LB28-51200-I3',
                    'info'                  : 'Filtered Carriers - 10 Hz Wide - 0.15625 characters per second, 0.9375 bits per second.',
                    'carrier_separation'    : 5,

                    'fft_filter'           : (-2.641,3.476,-3.476,2.641),
                    'fft_interpolate'      : (-2.588,0.729,-0.729,2.588),
                    'parameters'            : (1500, 0.727, 0.82, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.894),
                    'downconvert_shift'     : 0.744,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),

        }, 



        'LB28-51200-I3' :{ 
                    'inherit_from'          : 'LB28-I3-BASE',
                    'info'                  : '0.15625 characters per second, 0.9375 bits per second.',
                    'symbol_block_size'     : 51200,
                    'pulses_per_block'      : 512,   #1024,
                    'symbol_wave_function'  : self.osmod.mod_2fsk8psk.fivehundredtwelfths_symbol_wave_function,
                    #'fft_filter'            : (-0.5, 0.5, -0.5, 0.5),
                    #'fft_interpolate'       : (-1, 1, -1, 1),
                    #'fft_filter'            : (-1, 1, -1, 1),
                    #'fft_interpolate'       : (-0.75, 0.3, -0.3, 0.75),
                    #'fft_filter'           : (-1.4, 1.4, -1.4, 1.4),
                    #'fft_interpolate'      : (-1.4, 1.4, -1.4, 1.4),
                    'fft_filter'            : (-0.8, 0.8, -0.8, 0.8),
                    'fft_interpolate'       : (-0.8, 0.8, -0.8, 0.8),
                    #'I3_parameters'         : (0.99, 0.99, 2e-3, 'D-E', 0.013),
                    #'I3_parameters'         : (0.99, 0.99, 2e-3, 'E-E', 0.267),
                    'I3_parameters'         : (0.99, 0.99, 2e-3, 'A-D', 0.619),
                    #'I3_parameters'         : (0.99, 0.99, 2e-3, 'A-B', 0.34),
                    #'I3_parameters'         : (0.99, 0.99, 2e-3, 'B-E', 0.567),
                    #'I3_combine'            : ocn.INTRA_COMBINE_TYPE3,
                    #'downconvert_shift'     : 0.6,
                    #'parameters'            : (1700, 0.822, 0.997, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
        }, 

        'LB28-25600-I3E' :{ 
                    'inherit_from'          : 'LB28-25600-I3',
                    'extrapolate'           : 'yes',
        }, 


        'LB28-25600-I3-N12' :{ 

                    'inherit_from'        : 'LB28-I3-BASE',
                    'info'                  : 'Narrow 12 Hz - 0.3125 characters per second, 1.875 bits per second.',
                    'symbol_block_size'     : 25600,
                    'pulses_per_block'      : 256,
                    'symbol_wave_function'  : self.osmod.mod_2fsk8psk.twohundredfiftysixths_symbol_wave_function,

                    'fft_filter'           : (-0.6, 0.6, -0.6, 0.6),
                    'fft_interpolate'      : (-1.4, 1.4, -1.4, 1.4),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.177), # 12 Hz
                    'downconvert_shift'     : 0.175,
                    'parameters'            : (1500, 0.216, 0.925, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),

                    'carrier_separation'    : 10,
                    #'carrier_separation'    : 7,

                    #params for 15 Hz wide signal
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'D-D', 0.552), # 15 Hz
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'A-C', 0.434), # 9 Hz

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 12, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 12, 5, 50),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -18.12438208730191,  18.74388701266639, 0], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-25600-I3-N6' :{ 

                    'inherit_from'        : 'LB28-25600-I3',
                    'info'                  : 'Narrow 6 Hz - 0.3125 characters per second, 1.875 bits per second.',

                    'carrier_separation'    : 4,

                    'fft_filter'           : (-0.6, 2.4, -2.4, 0.6), # 2 of 6 - 1 of 10 @ 18 - 3 of 6 - 2 of 10
                    'fft_interpolate'      : (-0.6, 1.0, -1.0, 0.6), # 3 of 6 - 3 of 10
                    'parameters'            : (1500, 0.368, 0.918, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), # 2 of 6 - 6 of 12
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.684), # 4 of 6
                    'downconvert_shift'     : 0.461, # 4 of 6 - 4 of 10 @18

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 6, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 6, 5, 50),

        }, 


        'LB28-25600-I3-FC50' :{ 
                    'inherit_from'          : 'LB28-25600-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.3125 characters per second, 1.875 bits per second.',
                    'carrier_separation'    : 50,

                    'fft_filter'            : (-0.694,0.767,-0.767,0.694),
                    'fft_interpolate'       : (-0.99,0.866,-0.866,0.99),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-C', 0.676),
                    'downconvert_shift'     : 0.414, 
                    'parameters'            : (1500, 0.115, 0.945, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 25), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 25), 2, 50),

        }, 



        'LB28-25600-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-25600-I3',
                    'info'                  : 'Filtered Carriers - 41.2 Hz Wide - 0.3125 characters per second, 1.875 bits per second.',
                    'carrier_separation'    : 40,

                    'fft_filter'            : (-0.837,0.819,-0.819,0.837),
                    'fft_interpolate'       : (-0.329,0.61,-0.61,0.329),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-D', 0.15),
                    'downconvert_shift'     : 0.28, 
                    'parameters'            : (1500, 0.096, 0.999, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.99956283005463, 20.038624723578778, 0], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-25600-I3-FC40' :{ 
                    'inherit_from'          : 'LB28-25600-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.3125 characters per second, 1.875 bits per second.',
                    'carrier_separation'    : 40,

                    'fft_filter'            : (-0.516,0.643,-0.643,0.516),
                    'fft_interpolate'       : (-0.677,0.756,-0.756,0.677),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.944),
                    'downconvert_shift'     : 0.969, 
                    'parameters'            : (1500, 0.02, 0.888, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-56, 20), 2, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-56, 20), 2, 40),
                    'tx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -47, 2, 40),
                    'rx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -47, 2, 40),

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.99956283005463, 20.038624723578778, 0], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-25600-I3-FC25' :{ 
                    'inherit_from'          : 'LB28-25600-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.3125 characters per second, 1.875 bits per second.',
                    'carrier_separation'    : 25,

                    'fft_filter'            : (-0.391,0.628,-0.628,0.391),
                    'fft_interpolate'       : (-1.142,0.468,-0.468,1.142),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.313),
                    'downconvert_shift'     : 0.008, 
                    'parameters'            : (1500, 0.578, 0.977, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 12.5), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 12.5), 2, 50),

        }, 



        'LB28-25600-I3-FC20' :{ 
                    'inherit_from'          : 'LB28-25600-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.3125 characters per second, 1.875 bits per second.',
                    'carrier_separation'    : 20,

                    'fft_filter'            : (-0.619,0.657,-0.657,0.619),
                    'fft_interpolate'       : (-0.495,0.351,-0.351,0.495),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.818),
                    'downconvert_shift'     : 0.885, 
                    'parameters'            : (1500, 0.621, 0.819, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 10), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 10), 2, 50),

        }, 



        'LB28-25600-I3-FC10' :{ 
                    'inherit_from'          : 'LB28-25600-I3',
                    'info'                  : 'Filtered Carriers - 10Hz Wide - 0.3125 characters per second, 1.875 bits per second. ',
                    'carrier_separation'    : 10,

                    'fft_filter'           : (-0.662,0.755,-0.755,0.662),
                    'fft_interpolate'      : (-0.796,0.687,-0.687,0.796),
                    'parameters'            : (1500, 0.433, 0.951, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-C', 0.799),
                    'downconvert_shift'     : 0.711,

                    #Filter carriers
                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 5), 2, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 5), 2, 50),

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 5, 50), 
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 5, 50),

        }, 




        'LB28-25600-I3-FC5' :{ 
                    'inherit_from'        : 'LB28-25600-I3',
                    'info'                  : 'Filtered Carriers - 10 Hz Wide - 0.3125 characters per second, 1.875 bits per second.',
                    'carrier_separation'    : 5,

                    'fft_filter'           : (-0.986,0.628,-0.628,0.986),
                    'fft_interpolate'      : (-0.644,0.419,-0.419,0.644),
                    'parameters'            : (1500, 0.697, 0.929, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.397),
                    'downconvert_shift'     : 0.147,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 2.5), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 2.5), 2, 50),

        }, 




        'LB28-25600-I3' :{ 

                    'inherit_from'        : 'LB28-I3-BASE',
                    'info'                  : '0.3125 characters per second, 1.875 bits per second.',
                    'symbol_block_size'     : 25600,
                    'pulses_per_block'      : 256,
                    'symbol_wave_function'  : self.osmod.mod_2fsk8psk.twohundredfiftysixths_symbol_wave_function,

                    'fft_filter'           : (-1.4, 1.4, -1.4, 1.4),
                    'fft_interpolate'      : (-1.4, 1.4, -1.4, 1.4),

                    # params for 48 Hz wide signal
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.41),
                    'parameters'            : (1500, 0.216, 0.925, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -18.125, 19.014, 0], # available, low freq, hi freq
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -18.12438208730191,  18.74388701266639, 0], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-12800-I3E' :{ 
                    'inherit_from'          : 'LB28-12800-I3',
                    'extrapolate'           : 'yes',
        }, 


        'LB28-12800-I3-N6' :{ 
                    'inherit_from'        : 'LB28-12800-I3',
                    'info'                  : 'Narrow 6 Hz - 0.625 characters per second, 3.75 bits per second.',
                    'carrier_separation'    : 4,

                    #'fft_filter'           : (-1.4, 1.4, -1.4, 1.4),
                    #'fft_interpolate'      : (-1.4, 1.4, -1.4, 1.4),
                    'parameters'            : (1500, 0.35, 0.78, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.172),
                    'downconvert_shift'     : 0.784,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 6, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 6, 5, 50),

        }, 




        'LB28-12800-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-12800-I3',
                    'info'                  : 'FFT Filtered - 42.5 Hz Wide - 0.625 characters per second, 3.75 bits per second.',
                    'carrier_separation'    : 40,

                    'fft_filter'            : (-1.287,0.962,-0.962,1.287),
                    'fft_interpolate'       : (-1.08,0.735,-0.735,1.08),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.916),
                    'downconvert_shift'     : 0.972, 
                    'parameters'            : (1500, 0.166, 0.953, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.999123788891893, 20.07729049292766, 0], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-12800-I3-FC40' :{ 
                    'inherit_from'          : 'LB28-12800-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.625 characters per second, 3.75 bits per second.',
                    'carrier_separation'    : 40,

                    'fft_filter'            : (-0.694,0.998,-0.998,0.694),
                    'fft_interpolate'       : (-0.718,0.847,-0.847,0.718),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.916),
                    'downconvert_shift'     : 0.018, 
                    'parameters'            : (1500, 0.166, 0.953, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-56, 20), 2, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-56, 20), 2, 40),
                    'tx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -47, 2, 40),
                    'rx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -47, 2, 40),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.999111399308504, 20.00360635952279, 0], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-12800-I3-FC25' :{ 
                    'inherit_from'          : 'LB28-12800-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.625 characters per second, 3.75 bits per second.',
                    'carrier_separation'    : 25,

                    'fft_filter'            : (-0.812,1.555,-1.555,0.812),
                    'fft_interpolate'       : (-1.747,0.714,-0.714,1.747),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.916),
                    'downconvert_shift'     : 0.476, 
                    'parameters'            : (1500, 0.166, 0.953, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 12.5), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 12.5), 2, 50),

        }, 



        'LB28-12800-I3-FC20' :{ 
                    'inherit_from'          : 'LB28-12800-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 0.625 characters per second, 3.75 bits per second.',
                    'carrier_separation'    : 20,

                    'fft_filter'            : (-0.812,1.555,-1.555,0.812),
                    'fft_interpolate'       : (-1.747,0.714,-0.714,1.747),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.916),
                    'downconvert_shift'     : 0.476, 
                    'parameters'            : (1500, 0.166, 0.953, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 10), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 10), 2, 50),

        }, 



        'LB28-12800-I3-FC10-VFEC' :{ 
                    'inherit_from'          : 'LB28-12800-I3-FC10',
                    'info'                  : 'Filtered Carriers - 10Hz Wide - 0.625 characters per second, 3.75 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletFEC,
                    'FEC'                  : ocn.FEC_VITERBI,
                    'fec_params'           : (13 , 5890 , 6271, []),
                    'holographic_decode'   : ocn.HOLOGRAPH_DECODE_NONE,
                    'msg_sections'         : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'             : ocn.MSGTYPE_FIXED_LENGTH,
                    'extrapolate_seqlen'   : 8,

        }, 


        'LB28-12800-I3-FC10' :{ 
                    'inherit_from'          : 'LB28-12800-I3',
                    'info'                  : 'Filtered Carriers - 12Hz Wide - 0.625 characters per second, 3.75 bits per second. ',
                    'carrier_separation'    : 10,

                    'fft_filter'            : (-1.006,0.698,-0.698,1.006),
                    'fft_interpolate'       : (-1.96,2.326,-2.326,1.96),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-E', 0.945),
                    'downconvert_shift'     : 0.072,
                    'parameters'            : (1500, 0.603, 0.967, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),

                    #Filter carriers
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 5, 50), 
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 5, 50),

        }, 





        'LB28-12800-I3-FC5' :{ 
                    'inherit_from'        : 'LB28-12800-I3',
                    'info'                  : 'Filtered Carriers - 10 Hz Wide - 0.625 characters per second, 3.75 bits per second.',
                    'carrier_separation'    : 5,

                    'fft_filter'           : (-1.056,1.662,-1.662,1.056),
                    'fft_interpolate'      : (-1.148,1.139,-1.139,1.148),
                    'parameters'            : (1500, 0.608, 0.786, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.646),
                    'downconvert_shift'     : 0.872,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),

        }, 




        'LB28-12800-I3-GC32' :{ 
                    'inherit_from'          : 'LB28-12800-I3',
                    'info'                  : 'Filtered Carriers - 0.625 characters per second, 3.75 bits per second.',

                    'fft_filter'           : (-1.27, 0.93, -0.93, 1.27),
                    'fft_interpolate'      : (-1.34, 1.95, -1.95, 1.34),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-D', 0.405),
                    'downconvert_shift'     : 0.399,

                    #Filter carriers
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 32, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 32, 5, 50),

        }, 


        'LB28-12800-I3' :{ 

                    'inherit_from'          : 'LB28-I3-BASE',
                    'info'                  : '0.625 characters per second, 3.75 bits per second.',
                    'symbol_block_size'     : 12800,
                    'pulses_per_block'      : 128,
                    'symbol_wave_function'  : self.osmod.mod_2fsk8psk.onehundredtwentyeighths_symbol_wave_function,

                    'fft_filter'            : (-1, 1, -1, 1),
                    'fft_interpolate'       : (-1, 1, -1, 1),
                    'downconvert_shift'     : 0.374,
                    'parameters'            : (1500, 0.704, 0.982, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.413),

                    #'resample_params'       : [ocn.RESAMPLE_AVAILABLE, -18.123760536729833, 18.737747429275032, 0], # available, low freq relative center, hi freq relative center

        }, 


        #'LB28-6400-I3-B' :{ 
        #            'inherit_from'        : 'LB28-I3-BASE',
        #            'info'                  : 'based on nearest test mode LB28-6400-128-2-15-I - 1.25 characters per second, 7.5 bits per second',
        #            'symbol_block_size'     : 6400,
        #            'pulses_per_block'      : 128,
        #            'symbol_wave_function'  : self.osmod.mod_2fsk8psk.onehundredtwentyeighths_symbol_wave_function,
        #}, 


        'LB28-6400-I3-DP' :{ 
                    'inherit_from'          : 'LB28-6400-I3',
                    'doppler_adjust'        : ocn.DOPPLER_ADJUST_ALL,
        }, 


        'LB28-6400-I3E' :{ 
                    'inherit_from'          : 'LB28-6400-I3',
                    'extrapolate'           : 'yes',
        }, 




        'LB28-6400-I3-FC50' :{ 
                    'inherit_from'          : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 1.25 characters per second, 7.5 bits per second.',
                    'carrier_separation'    : 50,

                    'fft_filter'            : (-1.916,1.877,-1.877,1.916),
                    'fft_interpolate'       : (-1.221,1.631,-1.631,1.221),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.826),
                    'downconvert_shift'     : 0.691, 
                    'parameters'            : (1500, 0.856, 0.747, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 25), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 25), 2, 50),


        }, 



        'LB28-6400-I3-FF40-VCE' :{ 
                    'inherit_from'         : 'LB28-6400-I3-FF40',
                    'info'                 : 'VFEC with CRC and Extrapolate - 10Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-6400-I3-FF40',

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.753658264565956, 20.16455354338609, 729600], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-6400-I3-FF40-VC' :{ 
                    'inherit_from'         : 'LB28-6400-I3-FF40',
                    'info'                 : 'VFEC with CRC - 68 Hz Wide - 6.66 characters per second, 40.0 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.753658264565956, 20.16455354338609, 729600], # available, low freq relative center, hi freq relative center

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.977719087666856, 19.88910886669055, 729600], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-6400-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-6400-I3',
                    'info'                  : 'FFT Filtered - 45 Hz Wide - 1.25 characters per second, 7.5 bits per second.',
                    'carrier_separation'    : 40,

                    
                    'fft_filter'            : (-1.953,1.984,-1.984,1.953),
                    'fft_interpolate'       : (-0.763,2.357,-2.357,0.763),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.854),
                    'downconvert_shift'     : 0.295, 
                    'parameters'            : (1500, 0.289, 0.819, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.998250212553103, 20.154606979244818, 409600], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-6400-I3-FC40' :{ 
                    'inherit_from'          : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 1.25 characters per second, 7.5 bits per second.',
                    'carrier_separation'    : 40,

                    
                    'fft_filter'            : (-1.953,1.984,-1.984,1.953),
                    'fft_interpolate'       : (-0.763,2.357,-2.357,0.763),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.854),
                    'downconvert_shift'     : 0.295, 
                    'parameters'            : (1500, 0.289, 0.819, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 20), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 20), 2, 50),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.998223443160896, 20.15451539055539, 0], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-6400-I3-FC25-VCE' :{ 
                    'inherit_from'         : 'LB28-6400-I3-FC25',
                    'info'                 : 'VFEC with CRC and Extrapolate - 10Hz Wide - 1.25 characters per second, 7.5 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-6400-I3-FC25',
                    #'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_MULTI_HIGH, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  
                    #'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 16),      # enable, encode crc_segment_size, decode crc_segment_size  

        }, 


        'LB28-6400-I3-FC25-CE' :{ 
                    'inherit_from'         : 'LB28-6400-I3-FC25',
                    'info'                 : 'CRC with Extrapolate - 10Hz Wide - 1.25 characters per second, 7.5 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTriplet,

                    'rotation_table_name'  : 'LB28-6400-I3-FC25',
                    'crc_params'           : (ocn.CRC_ENABLE, ocn.EXTRAPOLATE_MULTI_HIGH, 8, 8),      # enable, encode crc_segment_size, decode crc_segment_size  

        }, 


        'LB28-6400-I3-FC25' :{ 
                    'inherit_from'          : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 36 Hz Wide - 1.25 characters per second, 7.5 bits per second. ',
                    'carrier_separation'    : 25,

                    
                    'fft_filter'            : (-1.859,2.158,-2.158,1.859),
                    'fft_interpolate'       : (-1.378,1.472,-1.472,1.378),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.251),
                    'downconvert_shift'     : 0.729, 
                    'parameters'            : (1500, 0.266, 0.99, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'receive_pre_filter'    : ocn.RCV_PRE_FILTER_DISABLE,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 12.5), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 12.5), 2, 50),

        }, 



        'LB28-6400-I3-FC20' :{ 
                    'inherit_from'          : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 36 Hz Wide - 1.25 characters per second, 7.5 bits per second. ',
                    'carrier_separation'    : 20,

                    
                    'fft_filter'            : (-1.432,1.947,-1.947,1.432),
                    'fft_interpolate'       : (-2.252,2.438,-2.438,2.252),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.251),
                    'downconvert_shift'     : 0.011, 
                    'parameters'            : (1500, 0.266, 0.99, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 10), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 10), 2, 50),

        }, 




        'LB28-6400-I3-FC16' :{ 
                    'inherit_from'          : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 30 Hz Wide - 1.25 characters per second, 7.5 bits per second. ',
                    'carrier_separation'    : 16,

                    
                    'fft_filter'            : (-1.255,2.259,-2.259,1.255),
                    'fft_interpolate'       : (-1.585,0.646,-0.646,1.585),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.58),
                    'downconvert_shift'     : 0.816, 
                    'parameters'            : (1500, 0.366, 0.93, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #Filter carriers
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -14, 4, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -14, 4, 50),

        }, 



        'LB28-6400-I3-FC15' :{ 
                    'inherit_from'          : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 1.25 characters per second, 7.5 bits per second.',
                    'carrier_separation'    : 15,

                    #'fft_filter'            : (-1.66,1.92,-1.92,1.66),
                    #'fft_interpolate'       : (-2.01,1.93,-1.93,2.01),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'B-C', 0.6),
                    #'downconvert_shift'     : 0.836, 
                    #'parameters'            : (1500, 0.331, 0.63, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 2, 4, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 2, 4, 50),
                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -49, 4, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -49, 4, 50),

                    #'extrapolate'           : 'yes',

        }, 


        'LB28-6400-I3-FC10-VFEC' :{ 
                    'inherit_from'          : 'LB28-6400-I3-FC10',
                    'info'                  : 'Filtered Carriers - 10Hz Wide - 1.25 characters per second, 7.5 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletFEC,
                    'FEC'                  : ocn.FEC_VITERBI,
                    'fec_params'           : (13 , 5890 , 6271, []),
                    'holographic_decode'   : ocn.HOLOGRAPH_DECODE_NONE,
                    'msg_sections'         : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'             : ocn.MSGTYPE_FIXED_LENGTH,
                    'extrapolate_seqlen'   : 8,

        }, 


        'LB28-6400-I3-FC10' :{ 
                    'inherit_from'          : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 10Hz Wide - 1.25 characters per second, 7.5 bits per second. ',
                    'carrier_separation'    : 10,

                    'fft_filter'            : (-2.27,2.126,-2.126,2.27),
                    'fft_interpolate'       : (-2.318,2.407,-2.407,2.318),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.458),
                    'downconvert_shift'     : 0.328,
                    'parameters'            : (1500, 0.32, 0.993, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #Filter carriers
                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 5, 50), 
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 5, 50),
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -2, 5, 50), 
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -2, 5, 50),

        }, 




        'LB28-6400-I3-FC5' :{ 
                    'inherit_from'        : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 4 Hz Wide - 1.25 characters per second, 7.5 bits per second',
                    'carrier_separation'    : 5,

                    'fft_filter'           : (-2.641,3.476,-3.476,2.641),
                    'fft_interpolate'      : (-2.588,0.729,-0.729,2.588),
                    'parameters'            : (1500, 0.727, 0.82, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.894),
                    'downconvert_shift'     : 0.744,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),

        }, 



        'LB28-6400-I3-FC4' :{ 
                    'inherit_from'        : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 4 Hz Wide - 1.25 characters per second, 7.5 bits per second',
                    'carrier_separation'    : 4,

                    'fft_filter'           : (-2.28,2.84,-2.84,2.28),
                    'fft_interpolate'      : (-2.01,3.72,-3.72,2.01),
                    #'parameters'            : (1500, 0.35, 0.78, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-C', 0.47),
                    'downconvert_shift'     : 0.944,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),

        }, 



        'LB28-6400-I3-FC3' :{ 
                    'inherit_from'        : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 7.25 Hz Wide - 1.25 characters per second, 7.5 bits per second',
                    'carrier_separation'    : 3,

                    'fft_filter'           : (-2.12,1.52,-1.52,2.12),
                    'fft_interpolate'      : (-2.0,1.5,-1.5,2.0),
                    'parameters'            : (1500, 0.6, 0.928, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-E', 0.111),
                    'downconvert_shift'     : 0.44,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),

        }, 



        'LB28-6400-I3-FC2' :{ 
                    'inherit_from'        : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 5.47 Hz Wide - 1.25 characters per second, 7.5 bits per second',
                    'carrier_separation'    : 2,

                    'fft_filter'           : (-1.737,1.135,-1.135,1.737),
                    'fft_interpolate'      : (-2.311,1.21,-1.21,2.311),
                    'parameters'            : (1500, 0.589, 0.721, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-D', 0.147),
                    'downconvert_shift'     : 0.552,

                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -31, 2, 30),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -31, 2, 30),

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),

        }, 


        'LB28-6400-I3-FC1' :{ 
                    'inherit_from'        : 'LB28-6400-I3',
                    'info'                  : 'Filtered Carriers - 4 Hz Wide - 1.25 characters per second, 7.5 bits per second',
                    'carrier_separation'    : 1,

                    'fft_filter'           : (-1.737,1.135,-1.135,1.737),
                    'fft_interpolate'      : (-2.311,1.21,-1.21,2.311),
                    'parameters'            : (1500, 0.589, 0.721, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-D', 0.147),
                    'downconvert_shift'     : 0.552,

                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -19, 4, 40),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -19, 4, 40),

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),

        }, 


        'LB28-6400-I3' :{ 

                    'inherit_from'          : 'LB28-I3-BASE',
                    'info'                  : '1.25 characters per second, 7.5 bits per second',
                    'symbol_block_size'     : 6400,
                    'pulses_per_block'      : 64,
                    'symbol_wave_function'  : self.osmod.mod_2fsk8psk.sixtyfourths_symbol_wave_function,

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.497683197851984, 18.725503490166602, 0], # available, low freq relative center, hi freq relative center


                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-E', 0.544),
                    'parameters'            : (1500, 0.27, 1.0, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),   #3 of 3 almost perfect!!!

                    #'rotation_increments'   : 100,

                    #'extrapolate'           : 'yes',
        }, 



        'LB28-4800-I3-FF40-VCE' :{ 
                    'inherit_from'         : 'LB28-4800-I3-FF40',
                    'info'                 : 'VFEC with CRC and Extrapolate - 10Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-4800-I3-FF40',

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.670706666666547, 20.21941212303068, 547200], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-4800-I3-FF40-VC' :{ 
                    'inherit_from'         : 'LB28-4800-I3-FF40',
                    'info'                 : 'VFEC with CRC - 68 Hz Wide - 6.66 characters per second, 40.0 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.670706666666547, 20.21941212303068, 547200], # available, low freq relative center, hi freq relative center

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.940394686391073, 19.886609527820383, 547200], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.940969230026894, 19.878640935672593, 547200], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.969261359199436, 20.02764426720705, 547200], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-4800-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 36 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 40,
                    'symbol_block_size'     : 4800,
                    'pulses_per_block'      : 48,
                    
                    'fft_filter'            : (-2.976,6.303,-6.303,2.976),
                    'fft_interpolate'       : (-3.273,2.109,-2.109,3.273),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'D-E', 0.764),
                    'downconvert_shift'     : 0.531, 
                    'parameters'            : (1500, 0.91, 0.883, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.99766044511125, 19.951956666666547, 307200], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.997660315078747, 19.952316666666547, 307200], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.997591297824556, 19.953117948717818, 307200], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.99803220805211, 19.953117948717818, 307200], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-4800-I3-FF25' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 36 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 25,
                    'symbol_block_size'     : 4800,
                    'pulses_per_block'      : 48,
                    
                    'fft_filter'            : (-4.107,3.675,-3.675,4.107),
                    'fft_interpolate'       : (-5.375,4.871,-4.871,5.375),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-D', 0.656),
                    'downconvert_shift'     : 0.525, 
                    'parameters'            : (1500, 0.91, 0.883, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -11.664357399349683, 13.33737333333329, 0], # available, low freq relative center, hi freq relative center

        }, 




        'LB28-3200-I3E-FEC' :{ 
                    'inherit_from'          : 'LB28-3200-I3-FEC',
                    'extrapolate'           : 'yes',
        }, 


        'LB28-3200-I3-VFEC' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletFEC,
                    'FEC'                  : ocn.FEC_VITERBI,
                    'fec_params'           : (13 , 5890 , 6271, []),
                    'holographic_decode'   : ocn.HOLOGRAPH_DECODE_NONE,
                    'msg_sections'         : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'             : ocn.MSGTYPE_FIXED_LENGTH,

                    'extrapolate_seqlen'   : 8,

        }, 


        'LB28-3200-I3E' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'extrapolate'           : 'yes',
        }, 


        'LB28-3200-I3-FC40-LFEC' :{ 
                    'inherit_from'          : 'LB28-3200-I3-FC40',
                    'info'                  : 'LDPC - Filtered Carriers - 10 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'inherit_from'          : 'LB28-3200-I3-FC10-VFEC',

                    'FEC'                   : ocn.FEC_LDPC,
                    #'fec_params'           : (400, 361, 2, 20, 500),   # 10/12
                    #'fec_params'           : (400, 381, 2, 40, 500), # not as effective    10/12
                    #'fec_params'            : (400, 339, 4, 25, 500),    # 10/12
                    #'fec_params'           : (500, 481, 2, 50, 500),   # works well     10/14
                    #'fec_params'            : (500, 401, 2, 10, 500),  # works well     10/14
                    'fec_params'            : (560, 339, 4, 10, 7),     # works well     10/15
                    #'fec_params'           : (600, 481, 2, 10, 500),       # 10/17
                    #'fec_params'           : (600, 589, 2, 100, 500),      # 10/17
                    #'fec_params'           : (600, 581, 2, 60, 500),      # 10/17

                    #'fec_params'            : (1005, 202, 2, 3, 500),     # 10/9 ?????
                    #'fec_params'            : (1665, 202, 4, 5, 500),    #??????

        }, 


        'LB28-3200-I3-FC50' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 50,

                    'fft_filter'            : (-3.05,3.26,-3.26,3.05),
                    'fft_interpolate'       : (-0.26,4.77,-4.77,0.26),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-E', 0.544),
                    'downconvert_shift'     : 0.37, 
                    'parameters'            : (1500, 0.603, 0.982, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_NOTCH, -50, 2, 40),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_NOTCH, -50, 2, 40),
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-50, 25), 2, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-50, 25), 2, 40),
                    'tx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -50, 2, 40),
                    'rx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -50, 2, 40),

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.996506976744286, 20.30920952738188, 0], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-3200-I3-FC40-VFEC' :{ 
                    'inherit_from'          : 'LB28-3200-I3-FC40',
                    'info'                  : 'Viterbi - Filtered Carriers - 52.6 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'text_encoder'          : self.osmod.mod_2fsk8psk.stringToTripletFEC,
                    'FEC'                   : ocn.FEC_VITERBI,
                    'fec_params'            : (11 , 861 , 2 , [0,1,1,1]), # 6 of 20 low distortion

                    'holographic_decode'    : ocn.HOLOGRAPH_DECODE_NONE,
                    'msg_sections'          : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'              : ocn.MSGTYPE_FIXED_LENGTH,
                    'extrapolate_seqlen'    : 8,

        }, 



        'LB28-3200-I3-FF40-VCE' :{ 
                    'inherit_from'         : 'LB28-3200-I3-FF40',
                    'info'                 : 'VFEC with CRC and Extrapolate - 10Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-3200-I3-FF40',

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.504039999999804, 20.32903999999985, 364800], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-3200-I3-FF40-VC' :{ 
                    'inherit_from'         : 'LB28-3200-I3-FF40',
                    'info'                 : 'VFEC with CRC - 68 Hz Wide - 6.66 characters per second, 40.0 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.504039999999804, 20.32903999999985, 364800], # available, low freq relative center, hi freq relative center

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.956033324120654, 20.325408783774947, 364800], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.95425397928443, 20.33269640568028, 364800], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-3200-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 40,

                    
                    #'fft_filter'            : (-3.08,2.6,-2.6,3.08),
                    #'fft_interpolate'       : (-6.22,6.05,-6.05,6.22),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'A-C', 0.626),
                    #'downconvert_shift'     : 0.336, 
                    #'parameters'            : (1500, 0.849, 0.948, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    # for simulation
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.996506934510535, 20.30920883921135, 0], # available, low freq relative center, hi freq relative center

                    #'lds_per_awgn'         : [[-19.996506934510535, 20.30920883921135],   
                    #                          [-19.99526443794616,  20.30732357250008],   
                    #                          [-19.995423508053136, 20.014290161348754]], 

                    # for audio
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.99742673777132, 20.01128173945517, 0], # available, low freq relative center, hi freq relative center

                    # audio_sample_1.wav
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.996506976744286, 20.30920952738188, 204800], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.997043250812794, 20.004039999999804, 0], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.996506976744286, 20.004039999999804, 0], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.997966191547903, 20.308233142901145, 204800], # available, low freq relative center, hi freq relative center


        }, 



        'LB28-3200-I3-FC40' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 40,

                    
                    'fft_filter'            : (-4.22,4.817,-4.817,4.22),
                    'fft_interpolate'       : (-6.22,6.05,-6.05,6.22),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-C', 0.626),
                    'downconvert_shift'     : 0.336, 
                    'parameters'            : (1500, 0.849, 0.948, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-50, 20), 2, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-50, 20), 2, 40),
                    'tx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -50, 2, 40),
                    'rx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -50, 2, 40),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.996453403351097, 20.308890247561976, 0], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-3200-I3-FF25-VCE' :{ 
                    'inherit_from'         : 'LB28-3200-I3-FF25',
                    'info'                 : 'VFEC with CRC and Extrapolate - 10Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    #'include_params'       : 'FEC_VITERBI_3_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-3200-I3-FF25',
                    #'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_MULTI_HIGH, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,   -12.004039999999804,  12.82903999999985, 0], # available, low freq relative center, hi freq relative center

        }, 

        'LB28-3200-I3-FF25' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 36 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 25,

                    
                    'fft_filter'            : (-4.107,3.675,-3.675,4.107),
                    'fft_interpolate'       : (-5.375,4.871,-4.871,5.375),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-D', 0.656),
                    'downconvert_shift'     : 0.525, 
                    'parameters'            : (1500, 0.91, 0.883, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 


                    #'dcs_type'              : ocn.DCS_FREQUENCY_SPECIFIC,
                    #'dcs_by_frequency'      : {'160':0.159, '200':0.601, '320':0.27, '640':0.27, '800':0.922, '960':0.291, '1000':0.622, '1010':0.616, '1040':0.78, '1080':0.707, '1120':0.51, '1160':0.12, '2000':0.76, '2640':0.866, '2720':0.97 },
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -17.495215152030596,  17.515281914900925, 247.1610],
                    #'resample_params_48k'  : [ocn.RESAMPLE_AVAILABLE,  -17.49399399399431,  17.515653291377703, 247.1610],

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -12.496394368592291, 12.504039999999804, 0], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-3200-I3-FC25' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 36 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 25,

                    
                    'fft_filter'            : (-3.855,3.686,-3.686,3.855),
                    'fft_interpolate'       : (-1.369,4.133,-4.133,1.369),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.6),
                    'downconvert_shift'     : 0.015, 
                    'parameters'            : (1500, 0.641, 0.536, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 


                    #'dcs_type'              : ocn.DCS_FREQUENCY_SPECIFIC,
                    #'dcs_by_frequency'      : {'160':0.159, '200':0.601, '320':0.27, '640':0.27, '800':0.922, '960':0.291, '1000':0.622, '1010':0.616, '1040':0.78, '1080':0.707, '1120':0.51, '1160':0.12, '2000':0.76, '2640':0.866, '2720':0.97 },
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -17.495215152030596,  17.515281914900925, 247.1610],
                    #'resample_params_48k'  : [ocn.RESAMPLE_AVAILABLE,  -17.49399399399431,  17.515653291377703, 247.1610],


                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 12.5), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 12.5), 2, 50),

        }, 



        'LB28-3200-I3-FC20' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 36 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 20,

                    
                    'fft_filter'            : (-3.855,3.686,-3.686,3.855),
                    'fft_interpolate'       : (-1.369,4.133,-4.133,1.369),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.6),
                    'downconvert_shift'     : 0.015, 
                    'parameters'            : (1500, 0.641, 0.536, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 10), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 10), 2, 50),

        }, 



        'LB28-3200-I3-FF16' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 36 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 16,

                    
                    'fft_filter'            : (-4.107,3.675,-3.675,4.107),
                    'fft_interpolate'       : (-5.375,4.871,-4.871,5.375),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-D', 0.656),
                    'downconvert_shift'     : 0.525, 
                    'parameters'            : (1500, 0.91, 0.883, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -7.496424796199335, 7.504039999999804, 0], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-3200-I3-FC16' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 30 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 16,

                    
                    'fft_filter'            : (-2.736,4.269,-4.269,2.736),
                    'fft_interpolate'       : (-3.996,2.898,-2.898,3.996),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-B', 0.75),
                    'downconvert_shift'     : 0.802, 
                    'parameters'            : (1500, 0.907, 0.512, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE5,

                    #Filter carriers
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -14, 4, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -14, 4, 50),

        }, 



        'LB28-3200-I3-FC10-LFEC' :{ 
                    'inherit_from'          : 'LB28-3200-I3-FC10',
                    'info'                  : 'LDPC - Filtered Carriers - 10 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'inherit_from'          : 'LB28-3200-I3-FC10-VFEC',

                    'FEC'                   : ocn.FEC_LDPC,
                    'fec_params'            : (560, 339, 4, 10, 6),     # works well
                    #'fec_params'            : (560, 339, 4, 10, -11),     # works well
                    #'fec_params'            : (560, 339, 4, 10, 0),     # works well

                    #'fec_params'           : (400, 361, 2, 20, 500),
                    #'fec_params'           : (400, 381, 2, 40, 500), # not as effective
                    #'fec_params'           : (500, 481, 2, 50, 500),   # works well
                    #'fec_params'            : (500, 401, 2, 10, 500),  # works well
                    #'fec_params'           : (600, 481, 2, 10, 500),
                    #'fec_params'           : (600, 589, 2, 100, 500),
                    #'fec_params'           : (600, 581, 2, 60, 500),
                    #'fec_params'            : (1005, 202, 2, 3, 500),  
                    #'fec_params'            : (1665, 202, 4, 5, 500),  
                    #'fec_params'            : (400, 339, 4, 25, 500),  
                    #'fec_params'            : (560, 339, 4, 10, 7),     # works well

        }, 



        'LB28-3200-I3-FC10-VFEC' :{ 
                    'inherit_from'          : 'LB28-3200-I3-FC10',
                    'info'                  : 'Viterbi - Filtered Carriers - 10 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'text_encoder'          : self.osmod.mod_2fsk8psk.stringToTripletFEC,

                    'FEC'                   : ocn.FEC_VITERBI,
                    'fec_params'            : (13 , 5890 , 6271, []),

                    'holographic_decode'    : ocn.HOLOGRAPH_DECODE_NONE,
                    'msg_sections'          : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'              : ocn.MSGTYPE_FIXED_LENGTH,
                    'extrapolate_seqlen'    : 8,

        }, 



        'LB28-3200-I3-FF10' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 36 Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 10,

                    
                    'fft_filter'            : (-4.107,3.675,-3.675,4.107),
                    'fft_interpolate'       : (-5.375,4.871,-4.871,5.375),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-D', 0.656),
                    'downconvert_shift'     : 0.525, 
                    'parameters'            : (1500, 0.91, 0.883, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -4.996505496374084, 5.309081915478828, 0], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-3200-I3-FC10' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 10Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 10,

                    'fft_filter'            : (-2.97, 5.25, -5.25, 2.97),
                    'fft_interpolate'       : (-3.12, 3.65, -3.65, 3.12),      
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.856),
                    'downconvert_shift'     : 0.028, 
                    'parameters'            : (1500, 0.498, 0.865, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),

                    #Filter carriers
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 3, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 3, 50),
                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 5, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 5, 50),

        }, 


        'LB28-3200-I3-FC5' :{ 
                    'inherit_from'          : 'LB28-3200-I3',
                    'info'                  : 'Filtered Carriers - 10Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'carrier_separation'    : 5,

                    'fft_filter'            : (-4.203,2.519,-2.519,4.203),
                    'fft_interpolate'       : (-4.886,5.063,-5.063,4.886),      
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.94),
                    'downconvert_shift'     : 0.165, 
                    'parameters'            : (1500, 0.233, 0.991, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),

                    'dcs_type'              : ocn.DCS_GENERAL,

                    #'rotation_increments'  : 40,

                    #Filter carriers
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -20, 3, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -20, 3, 50),

        }, 


        'LB28-3200-I3' :{ 

                    'inherit_from'          : 'LB28-I3-BASE',
                    'info'                  : '2.5 characters per second, 15 bits per second',
                    'symbol_block_size'     : 3200,
                    'pulses_per_block'      : 32,
                    'symbol_wave_function'  : self.osmod.mod_2fsk8psk.thirtyseconds_symbol_wave_function,

                    'fft_filter'            : (-4, 4, -4, 4),
                    'fft_interpolate'       : (-3, 2, -2, 3),
                    'downconvert_shift'     : 0.32, 
                    'parameters'            : (1500, 0.512, 0.466, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.748), 

                    #'dcs_type'              : ocn.DCS_GENERAL,
                    'dcs_type'              : ocn.DCS_FREQUENCY_SPECIFIC,
                    'dcs_by_frequency'      : {'160':0.159, '200':0.601, '320':0.27, '640':0.27, '800':0.922, '960':0.291, '1000':0.622, '1010':0.616, '1040':0.78, '1080':0.707, '1120':0.51, '1160':0.12, '2000':0.76, '2640':0.866, '2720':0.97 },

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -17.495215152030596,  17.515281914900925, 247.1610], # available, low freq, hi freq
                    #'resample_params_48k'  : [ocn.RESAMPLE_AVAILABLE,  -17.49399399399431,  17.515653291377703, 247.1610], # available, low freq, hi freq

                    #next only for 48k search
                    'persistent_search'     : (1, 0.95, -0.005, "yes"), #hi range, lo range, inc, scan entire range

                    'rotation_increments'  : 100,

        }, 



        'LB28-2400-I3-FF40-VCE' :{ 
                    'inherit_from'         : 'LB28-2400-I3-FF40',
                    'info'                 : 'VFEC with CRC and Extrapolate - 48.4 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-2400-I3-FF40',

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.337373333333062, 20.4373733333332, 273600], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-2400-I3-FF40-VC' :{ 
                    'inherit_from'         : 'LB28-2400-I3-FF40',
                    'info'                 : 'VFEC with CRC - 68 Hz Wide - 6.66 characters per second, 40.0 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.337373333333062, 20.4373733333332, 273600], # available, low freq relative center, hi freq relative center

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.938836896943712, 19.70615847821614, 273600], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-2400-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 48.4 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 40,
                    'symbol_block_size'     : 2400,
                    'pulses_per_block'      : 24,
                    
                    'fft_filter'            : (-4.942,5.638,-5.638,4.942),
                    'fft_interpolate'       : (-4.805,3.367,-3.367,4.805),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'D-E', 0.655),
                    'downconvert_shift'     : 0.841, 
                    'parameters'            : (1500, 0.417, 0.827, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE5,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.995960000000196, 20.004039999999804, 153600], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-2400-I3-FC38-VCE' :{ 
                    'inherit_from'         : 'LB28-2400-I3-FC38',
                    'info'                 : 'VFEC with CRC and Extrapolate - 61.4 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-2400-I3-FC38',

        }, 


        'LB28-2400-I3-FC38' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : '3.33 characters per second, 20.0 bits per second',
                    'carrier_separation'    : 38,
                    'symbol_block_size'     : 2400,
                    'pulses_per_block'      : 24,

                    'fft_filter'            : (-15.002,15.052,-15.052,15.002),
                    'fft_interpolate'       : (-9.962,4.368,-4.368,9.962),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.542),
                    'downconvert_shift'     : 0.123, 
                    'parameters'            : (1500, 0.363, 0.798, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'dcs_lpf'               : (1,110), 
                    #'dws_skew'              : (0.21, -0.85, 0.43, -0.04), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100
                    'dws_skew'              : (0.33, -0.94, 0.48, 0.11), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

                    'pulse_train_sigma'     : 3.0,
                    'pulse_start_sigma'     : 25.77,
                    'pulse_start_envelope_sigma' : 13.44,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 87, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 87, 5, 50),

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.995599430119228, 20.01816477187276, 0], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_UNAVAILABLE, -19.337373333333062, 20.4373733333332, 0], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_UNAVAILABLE, -19.995960000000196,  20.004039999999804, 0], # available, low freq relative center, hi freq relative center

        }, 




        'LB28-1800-I3-FC38-VCE' :{ 
                    'inherit_from'         : 'LB28-1800-I3-FC38',
                    'info'                 : 'VFEC with CRC and Extrapolate - 48.4 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-1800-I3-FC38',

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -16.89292888888872, 19.462626666666893, 205200], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-1800-I3-FC38-VC' :{ 
                    'inherit_from'         : 'LB28-1800-I3-FC38',
                    'info'                 : 'VFEC with CRC - 68 Hz Wide - 6.66 characters per second, 40.0 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -16.89292888888872, 19.462626666666893, 205200], # available, low freq relative center, hi freq relative center

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -17.697737251271974, 18.358173099415353, 205200], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-1800-I3-FC38' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : '4.44 characters per second, 26.66 bits per second',
                    'carrier_separation'    : 38,
                    'symbol_block_size'     : 1800,
                    'pulses_per_block'      : 18,

                    'fft_filter'            : (-4.612,5.403,-5.403,4.612),
                    'fft_interpolate'       : (-3.458,5.631,-5.631,3.458),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-E', 0.257),
                    'downconvert_shift'     : 0.199, 
                    'parameters'            : (1500, 0.792, 0.887, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'dcs_lpf'               : (1,110), 
                    #'dws_skew'              : (0.21, -0.85, 0.43, -0.04), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100
                    'dws_skew'              : (0.33, -0.94, 0.48, 0.11), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

                    'pulse_train_sigma'     : 3.0,
                    'pulse_start_sigma'     : 25.77,
                    'pulse_start_envelope_sigma' : 13.44,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 87, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 87, 5, 50),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.773737777778024,  18.32929333333368, 0], # available, low freq relative center, hi freq relative center


        }, 


        'LB28-1600-I3E-FEC' :{ 
                    'inherit_from'          : 'LB28-1600-I3-FEC',
                    'extrapolate'           : 'yes',

        }, 


        'LB28-1600-I3-VFEC' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletFEC,
                    'FEC'                  : ocn.FEC_VITERBI,
                    #'fec_params'           : (13 , 5890 , 6271, []),

                    #'fec_params'           : (16 , 32296 , 60585 , []),

                    #'fec_params'           : (15 , 15185 , 20156 , []),

                    #'fec_params'           : (16 , 35611 , 54909 , []), # excellent

                    #'fec_params'           : (11 , 519 , 1618 , []), 
                    'fec_params'           : (19 , 368434 , 396337 , []), 

                    #'fec_params'           : (14 , 3174 , 8763 , []),

                    #'fec_params'           : (17 , 48989 , 59656 , []), # not so good
                    #'fec_params'           : (19 , 141287 , 429400 , []),
                    #'fec_params'           : (19 , 20198 , 65681 , []), # not so good


                    'holographic_decode'   : ocn.HOLOGRAPH_DECODE_NONE,
                    'msg_sections'         : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'             : ocn.MSGTYPE_FIXED_LENGTH,

                    'pulse_train_sigma'     : 21.57,
                    'pulse_start_sigma'     : 21.2,
                    'pulse_start_envelope_sigma' : 16.48,

                    'extrapolate_seqlen'   : 8,
                    #'extrapolate'           : 'no',


        }, 


        'LB28-1600-I3E' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'extrapolate'           : 'yes',
        }, 


        # not effective
        'LB28-1600-I3-FC100' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 110.5 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 100,

                    
                    'fft_filter'            : (-5.24,1.96,-1.96,5.24),
                    'fft_interpolate'       : (-6.95,5.35,-5.35,6.95),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-C', 0.727),
                    'downconvert_shift'     : 0.184, 
                    'parameters'            : (1500, 0.167, 0.952, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-50, 50), 2, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-50, 50), 2, 40),
                    'tx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -50, 2, 40),
                    'rx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -50, 2, 40),


        }, 


        # bypass for now
        'LB28-1600-I3-FF80' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 91 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 80,

                    #'fft_filter'            : (-5.78,5.65,-5.65,5.78),
                    #'fft_interpolate'       : (-0.99,4.48,-4.48,0.99),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'C-C', 0.485),
                    #'downconvert_shift'     : 0.136, 
                    #'parameters'            : (1500, 0.926, 0.74, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 





        'LB28-1600-I3-FF50-VCE' :{ 
                    'inherit_from'         : 'LB28-1600-I3-FF50',
                    'info'                 : 'VFEC with CRC and Extrapolate - 61.4 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-1600-I3-FF50',

        }, 



        'LB28-1600-I3-FF50' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 61.4 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 50,

                    
                    'fft_filter'            : (-5.742,5.508,-5.508,5.742),
                    'fft_interpolate'       : (-3.911,4.778,-4.778,3.911),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-D', 0.769),
                    'downconvert_shift'     : 0.014, 
                    'parameters'            : (1500, 0.68, 0.496, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -24.995960000000196, 25.004039999999804, 0], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -24.004039999999804, 25.654039999999895, 0], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -24.820793926701526, 24.5546107312166, 0], # available, low freq relative center, hi freq relative center

        }, 





        'LB28-1600-I3-FC50' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 59.2 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 50,

                    
                    'fft_filter'            : (-6.599,7.551,-7.551,6.599),
                    'fft_interpolate'       : (-2.21,5.812,-5.812,2.21),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-C', 0.123),
                    'downconvert_shift'     : 0.036, 
                    'parameters'            : (1500, 0.003, 0.381, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-50, 25), 2, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-50, 25), 2, 40),
                    'tx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -50, 2, 40),
                    'rx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -50, 2, 40),

        }, 



        'LB28-1600-I3-FF40-VCE' :{ 
                    'inherit_from'         : 'LB28-1600-I3-FF40',
                    'info'                 : 'VFEC with CRC and Extrapolate - 48.4 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_3_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-1600-I3-FF40',

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,    -20.05439999999976, 20.647242410602985, 160000], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-1600-I3-FF40-VC' :{ 
                    'inherit_from'         : 'LB28-1600-I3-FF40',
                    'info'                 : 'VFEC with CRC - 68 Hz Wide - 6.66 characters per second, 40.0 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_3_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,    -20.05439999999976, 20.647242410602985, 182400], # available, low freq relative center, hi freq relative center

        }, 




        'LB28-1600-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 48.4 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 40,

                    
                    'fft_filter'            : (-5.789,5.427,-5.427,5.789),
                    'fft_interpolate'       : (-4.206,2.006,-2.006,4.206),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'D-E', 0.655),
                    'downconvert_shift'     : 0.841, 
                    'parameters'            : (1500, 0.417, 0.827, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE5,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.995960000000196, 20.004039999999804, 102400], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-1600-I3-FC40' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 52.6 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 40,

                    
                    'fft_filter'            : (-3.683,6.816,-6.816,3.683),
                    'fft_interpolate'       : (-3.57,3.367,-3.367,3.57),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-D', 0.886),
                    'downconvert_shift'     : 0.083, 
                    'parameters'            : (1500, 0.789, 0.67, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-50, 20), 2, 40),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-50, 20), 2, 40),
                    'tx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -50, 2, 40),
                    'rx_filter2'            : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -50, 2, 40),

        }, 


        'LB28-1600-I3-FF25-VCE' :{ 
                    'inherit_from'         : 'LB28-1600-I3-FF25',
                    'info'                 : 'VFEC with CRC and Extrapolate - 35.9 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-1600-I3-FF25',

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -14.004039999999804, 15.654039999999895, 0], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-1600-I3-FF25' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 35.9 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 25,

                    
                    'fft_filter'            : (-5.283,5.429,-5.429,5.283),
                    'fft_interpolate'       : (-3.94,3.282,-3.282,3.94),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'D-D', 0.661),
                    'downconvert_shift'     : 0.457, 
                    'parameters'            : (1500, 0.714, 0.723, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -14.995960000000196, 15.004039999999804, 0], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-1600-I3-FC25' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 36 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 25,

                    
                    'fft_filter'            : (-5.5,6.64,-6.64,5.5),
                    'fft_interpolate'       : (-3.86,1.05,-1.05,3.86),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.769),
                    'downconvert_shift'     : 0.699, 
                    'parameters'            : (1500, 0.381, 0.746, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 12.5), 2, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS_X2, (-15, 12.5), 2, 50),

        }, 




        'LB28-1600-I3-FF20' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 31.7 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 20,

                    
                    'fft_filter'            : (-5.481,9.931,-9.931,5.481),
                    'fft_interpolate'       : (-3.305,5.817,-5.817,3.305),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.627),
                    'downconvert_shift'     : 0.54, 
                    'parameters'            : (1500, 0.254, 0.911, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 




        'LB28-1600-I3-FC20' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 31.7 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 20,

                    
                    'fft_filter'            : (-5.481,9.931,-9.931,5.481),
                    'fft_interpolate'       : (-4.035,3.708,-3.708,4.035),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.627),
                    'downconvert_shift'     : 0.069, 
                    'parameters'            : (1500, 0.254, 0.911, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #Filter carriers
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 3, 3, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 3, 3, 50),

                    'tx_filter2'           : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_NOTCH_2, 40, 2, 30),
                    'rx_filter2'           : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_NOTCH_2, 40, 2, 30),

        }, 




        'LB28-1600-I3-FF16-VCE' :{ 
                    'inherit_from'         : 'LB28-1600-I3-FF16',
                    'info'                 : 'VFEC with CRC and Extrapolate - 26.7 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-1600-I3-FF16',

        }, 



        'LB28-1600-I3-FF16' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'FFT Filtered - 26.7 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 16,

                    
                    'fft_filter'            : (-5.974,4.514,-4.514,5.974),
                    'fft_interpolate'       : (-5.083,3.687,-3.687,5.083),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'D-D', 0.975),
                    'downconvert_shift'     : 0.031, 
                    'parameters'            : (1500, 0.315, 0.825, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 



        'LB28-1600-I3-FC16' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 30 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 16,

                    
                    'fft_filter'            : (-6.299,6.941,-6.941,6.299),
                    'fft_interpolate'       : (-3.219,3.708,-3.708,3.219),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'D-D', 0.113),
                    'downconvert_shift'     : 0.432, 
                    'parameters'            : (1500, 0.795, 0.939, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE5,

                    #Filter carriers
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -14, 4, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -14, 4, 50),

        }, 



        'LB28-1600-I3-FC10-LFEC' :{ 
                    'inherit_from'          : 'LB28-1600-I3-FC10',
                    'info'                  : 'LDPC - Filtered Carriers - 23.3 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',

                    'FEC'                   : ocn.FEC_LDPC,
                    'fec_params'            : (560, 339, 4, 10, 7),     # works well
                    #'fec_params'           : (500, 481, 2, 50, 500),   # works well     10/14
                    #'fec_params'            : (500, 401, 2, 10, 500),  # works well     10/14
                    #'fec_params'            : (560, 339, 4, 10, 7),     # works well     10/15

        }, 



        'LB28-1600-I3-FC10-VFEC2' :{ 
                    'inherit_from'          : 'LB28-1600-I3-FC10-VFEC',
                    'info'                  : 'Viterbi - Filtered Carriers - 23.3 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',

                    #'fec_params'            : (11 , 861 , 2 , [0,1,1,1]), # 6 of 20 low distortion
                    #'fec_params'            : (11, 861, 2, [0,1,1,1]), # 3 of 10 with low decode distortion
                    'fec_params'            : (19, 93986, 444204, [0,1,1,1]), # 6 of 10 but decode distortion
                    #'fec_params'            : (13 , 5248 , 4576 , [1,1,1,0])
                    #'fec_params'            : (12 , 16 , 2212 , [1,1,0,1])
                    #'fec_params'            : (11 , 6 , 675 , [1,0,1,1])
                    #'fec_params'            : (13 , 2419 , 669 , [1,1,1,0])


        }, 


        'LB28-1600-I3-FC10-VFEC' :{ 
                    'inherit_from'          : 'LB28-1600-I3-FC10',
                    'info'                  : 'Viterbi - Filtered Carriers - 23.3 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'text_encoder'          : self.osmod.mod_2fsk8psk.stringToTripletFEC,

                    'FEC'                   : ocn.FEC_VITERBI,

                    'fec_params'            : (11 , 861 , 2 , [0,1,1,1]), # 6 of 20 low distortion

                    #'fec_params'            : (12 , 1423 , 16 , [1,1,0,1]), # 2 of 20
                    #'fec_params'            : (11, 861, 2, [0,1,1,1]), # 3 of 10 with low decode distortion
                    #'fec_params'            : (19, 93986, 444204, [0,1,1,1]), # 6 of 10 but decode distortion

                    #'fec_params'            : (16 , 52915 , 12072 , [1,1,1,1,0,0,0,0,0,1,0,1]),
                    #'fec_params'            : (19 , 168183 , 20892 , [1,1,1,1,1,0,0,0,1,0,0,0]),
                    #'fec_params'            : (16 , 52915 , 12072 , [1,1,1,1,0,0,0,0,0,1,0,1]),

                    #'fec_params'            : (14, 9725, 8427, [1,1,1,1,0,1,0,0,1,0,0,0]),     #5/6       
                    #'fec_params'            : (17, 92104, 28536, [1,1,1,1,0,0,0,0,1,0,0,1]),     #5/6       
                    #'fec_params'            : (19, 125643, 152972, [1,1,1,1,0,1,0,0,1,0,1,0]),     #5/6       
                    #'fec_params'            : (18, 16519, 138370, [1,1,1,1,0,0,0,0,1,0,1,0]),     #5/6       
                    #'fec_params'            : (14, 1432, 528, [1,1,1,1,0,0,0,0,1,0,0,1]),     #5/6       
                    #'fec_params'            : (17, 68853, 40425, [1,1,1,1,0,0,0,0,1,0,0,1]),     #5/6       
                    #'fec_params'            : (17, 22831, 5325, [1,1,1,1,0,1,0,0,0,0,1,0]),     #5/6       



                    # also ran...
                    #'fec_params'            : (15, 20637, 7659, [1,0,1,1]), # 2 of 10
                    #'fec_params'            : (17 , 22952 , 31765, [0,1,1,1]), # 3 of 10
                    #'fec_params'            : (12 , 1933 , 942, []), # 2 of 10
                    #'fec_params'            : (13 , 5890 , 6271, []), # 7 of 10
                    #'fec_params'            : (11 , 317 , 1840, [1,1,0,1]), # 3 of 10

                    #'fec_params'           : (16, 120, 595, [1,0,0,0,1,0,1,0,1,1,1,0]),     #5/6       


                    'holographic_decode'    : ocn.HOLOGRAPH_DECODE_NONE,
                    'msg_sections'          : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'              : ocn.MSGTYPE_FIXED_LENGTH,
                    'extrapolate_seqlen'    : 8,

        }, 



        'LB28-1600-I3-FF10' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 31.7 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 10,

                    
                    'fft_filter'            : (-5.481,9.931,-9.931,5.481),
                    'fft_interpolate'       : (-3.305,5.817,-5.817,3.305),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.627),
                    'downconvert_shift'     : 0.54, 
                    'parameters'            : (1500, 0.254, 0.911, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 




        'LB28-1600-I3-FC10' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 23.3 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 10,

                    
                    'fft_filter'            : (-9.002,5.313,-5.313,9.002),
                    'fft_interpolate'       : (-9.158,2.2,-2.2,9.158),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.428),
                    'downconvert_shift'     : 0.355, 
                    'parameters'            : (1500, 0.923, 0.59, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #Filter carriers
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 4, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 4, 50),

        }, 



        'LB28-1600-I3-FF5' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 17.3 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 5,

                    
                    'fft_filter'            : (-5.855,4.149,-4.149,5.855),
                    'fft_interpolate'       : (-5.42,4.721,-4.721,5.42),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'D-D', 0.622),
                    'downconvert_shift'     : 0.684, 
                    'parameters'            : (1500, 0.676, 0.759, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 


        'LB28-1600-I3-FC5' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : 'Filtered Carriers - 17.3 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'carrier_separation'    : 5,

                    
                    'fft_filter'            : (-5.855,4.149,-4.149,5.855),
                    'fft_interpolate'       : (-5.42,4.721,-4.721,5.42),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'D-D', 0.622),
                    'downconvert_shift'     : 0.684, 
                    'parameters'            : (1500, 0.676, 0.759, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #Filter carriers
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 4, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 4, 50),

                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -10, 4, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -10, 4, 50),

                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -22, 4, 40),

        }, 


        'LB28-1600-I3' :{ 
                    'inherit_from'          : 'LB28-I3-BASE',
                    'info'                  : '5.0 characters per second, 30.0 bits per second',
                    'symbol_block_size'     : 1600,
                    'pulses_per_block'      : 16,
                    'symbol_wave_function'  : self.osmod.mod_2fsk8psk.sixteenths_symbol_wave_function,

                    'fft_filter'            : (-4, 4, -4, 4),
                    'fft_interpolate'       : (-3, 2, -2, 3),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-E', 0.856),
                    'downconvert_shift'     : 0.441,
                    'parameters'            : (1500, 0.273, 0.24, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), # 3 of 3

                    'persistent_search'     : (1, 0.95, -0.005, "yes"), #hi range, lo range, inc, scan entire range

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -17.68012094363803, 18.907336705869966, 247.1610], # available, low freq, hi freq

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 87, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 87, 5, 50),

        }, 



        'LB28-1200-I3-FF40-VCE' :{ 
                    'inherit_from'         : 'LB28-1200-I3-FF40',
                    'info'                 : 'VFEC with CRC and Extrapolate - 26.7 Hz Wide - 5.0 characters per second, 30.0 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-1200-I3-FF40',

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -18.671066666666547, 20.867620005001072, 120000], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-1200-I3-FF40-VC' :{ 
                    'inherit_from'         : 'LB28-1200-I3-FF40',
                    'info'                 : 'VFEC with CRC - 68 Hz Wide - 6.66 characters per second, 40.0 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -18.671066666666547, 20.867620005001072, 120000], # available, low freq relative center, hi freq relative center

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.881999606798672, 19.420887356321828, 136800], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.88001407895854, 19.410804678362638, 136800], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.87864093567282, 19.415834335776935, 136800], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.879487147225518, 19.41377081989799, 136800], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,   -19.878936009441077, 19.41509565110573, 136800], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-1200-I3-FF40' :{ 
                    'info'                 : '--- ',

                    'inherit_from'          : 'LB28-1600-I3',
                    'symbol_block_size'     : 1200,
                    'pulses_per_block'      : 12,
                    'carrier_separation'    : 40,

                    'fft_filter'            : (-9.268,9.914,-9.914,9.268),
                    'fft_interpolate'       : (-3.953,3.676,-3.676,3.953),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-B', 0.484),
                    'downconvert_shift'     : 0.103, 
                    'parameters'            : (1500, 0.155, 0.802, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'dcs_lpf'               : (1,110), 
                    'dws_skew'              : (0.33, -0.94, 0.48, 0.11), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

                    #'pulse_train_sigma'     : 3.0,
                    #'pulse_start_sigma'     : 25.77,
                    #'pulse_start_envelope_sigma' : 13.44,

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.995960000000196, 20.004039999999804, 76800], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-1200-I3-FC38-VC' :{ 
                    'inherit_from'         : 'LB28-1200-I3-FC38',
                    'info'                 : 'VFEC with CRC - 68 Hz Wide - 6.66 characters per second, 40.0 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -18.671066666666547, 20.867620005001072, 120000], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-1200-I3-FC38' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : '6.66 characters per second, 40.0 bits per second',
                    'carrier_separation'    : 38,
                    'symbol_block_size'     : 1200,
                    'pulses_per_block'      : 12,

                    'fft_filter'            : (-15.002,15.052,-15.052,15.002),
                    'fft_interpolate'       : (-9.962,4.368,-4.368,9.962),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.542),
                    'downconvert_shift'     : 0.123, 
                    'parameters'            : (1500, 0.363, 0.798, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'dcs_lpf'               : (1,110), 
                    #'dws_skew'              : (0.21, -0.85, 0.43, -0.04), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100
                    'dws_skew'              : (0.33, -0.94, 0.48, 0.11), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

                    'pulse_train_sigma'     : 3.0,
                    'pulse_start_sigma'     : 25.77,
                    'pulse_start_envelope_sigma' : 13.44,

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 87, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 87, 5, 50),

                    'resample_params'      : [ocn.RESAMPLE_UNAVAILABLE, -19.991472811032963, 20.039545781000243, 0], # available, low freq relative center, hi freq relative center

        }, 




        'LB28-1200-I3-FF25-HFM4' :{ 
                    'inherit_from'         : 'LB28-1200-I3-FF25',
                    'info'                  : 'Holographic Frequency Multiplexing - 4 Carriers. 13.2 characters per second, 80.0 bits per second',
                    'FDM'                  : "yes",

                    'FDM_parameters'       : [2, 54.0], #frequency division mutiplexing: multiplier, separation

                    'fft_filter'            : (-9.046,8.377,-8.377,9.046),
                    'fft_interpolate'       : (-5.831,9.514,-9.514,5.831),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-C', 0.044),
                    'downconvert_shift'     : 0.616, 
                    'parameters'            : (1500, 0.146, 0.947, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 


        'LB28-1200-I3-FF25' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : '--- ',

                    'symbol_block_size'     : 1200,
                    'pulses_per_block'      : 12,
                    'carrier_separation'    : 25,

                    'fft_filter'            : (-9.299,9.128,-9.128,9.299),
                    'fft_interpolate'       : (-3.052,5.236,-5.236,3.052),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.513),
                    'downconvert_shift'     : 0.599, 
                    'parameters'            : (1500, 0.23, 0.822, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'dcs_lpf'               : (1,110), 
                    'dws_skew'              : (0.33, -0.94, 0.48, 0.11), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

                    'pulse_train_sigma'     : 3.0,
                    'pulse_start_sigma'     : 25.77,
                    'pulse_start_envelope_sigma' : 13.44,

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    #?????????????????????
                    'resample_params'      : [ocn.RESAMPLE_UNAVAILABLE,  -13.329293333333453, 13.33737333333329, 0], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -13.31010101010088, 13.389898989899166, 0], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -13.304039999999759, 13.395960000000287, 0], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-1000-I3-FF38' :{ 
                    'inherit_from'          : 'LB28-600-I3-FF40',
                    'info'                  : '???  10.0 characters per second, 60.0 bits per second',
                    'carrier_separation'    : 38,
                    'symbol_block_size'     : 1000,
                    'pulses_per_block'      : 10,

                    'fft_filter'            : (-14.053,14.695,-14.695,14.053),
                    'fft_interpolate'       : (-3.317,11.968,-11.968,3.317),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.575),
                    'downconvert_shift'     : 0.904, 
                    'parameters'            : (1500, 0.206, 0.998, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'dcs_lpf'               : (1,110), 
                    'dws_skew'              : (0.21, -0.85, 0.43, -0.04), # downconvert_window_size, skew_1, skew_2 (opt).

                    'pulse_train_sigma'     : 3.0,
                    'pulse_start_sigma'     : 25.77,
                    'pulse_start_envelope_sigma' : 13.44,

        }, 



        'LB28-960-I3-FF25-HFM4' :{ 
                    'inherit_from'         : 'LB28-960-I3-FF25',
                    'info'                  : 'Holographic Frequency Multiplexing - 4 Carriers. 16.66 characters per second, 100.0 bits per second',
                    'FDM'                  : "yes",
                    'FDM_parameters'       : [2, 54.0], #frequency division mutiplexing: multiplier, separation

                    'fft_filter'            : (-10.036,10.381,-10.381,10.036),
                    'fft_interpolate'       : (-3.312,6.98,-6.98,3.312),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-C', 0.606),
                    'downconvert_shift'     : 0.726, 
                    'parameters'            : (1500, 0.662, 0.956, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 


        }, 

        'LB28-960-I3-FF25' :{ 
                    'inherit_from'          : 'LB28-1200-I3-FF25',
                    'info'                  : '8.33 characters per second, 50.0 bits per second',
                    'symbol_block_size'     : 960,
                    'pulses_per_block'      : 12,
                    'carrier_separation'    : 25,

                    'fft_filter'            : (-7.491,9.674,-9.674,7.491),
                    'fft_interpolate'       : (-6.994,5.803,-5.803,6.994),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.748),
                    'downconvert_shift'     : 0.455, 
                    'parameters'            : (1500, 0.498, 0.902, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'pulse_train_sigma'     : 3.0,
                    #'pulse_start_sigma'     : 25.77,
                    #'pulse_start_envelope_sigma' : 13.44,
                    'pulse_train_sigma'     : 12.47,
                    'pulse_start_sigma'     : 9.66,
                    'pulse_start_envelope_sigma' : 18.69,

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -8.329293333333453, 9.370960000000196, 0], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -8.370960000000196, 8.370960000000196, 0], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-900-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'symbol_block_size'     : 900,
                    'pulses_per_block'      : 9,
                    'carrier_separation'    : 40,

                    'fft_filter'            : (-3.683,6.816,-6.816,3.683),
                    'fft_interpolate'       : (-3.57,3.367,-3.367,3.57),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-D', 0.886),
                    'downconvert_shift'     : 0.083, 
                    'parameters'            : (1500, 0.789, 0.67, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 




        'LB28-900-I3-FF38' :{ 
                    'inherit_from'          : 'LB28-600-I3-FF40',
                    'info'                  : '???  10.0 characters per second, 60.0 bits per second',
                    'carrier_separation'    : 38,
                    'symbol_block_size'     : 900,
                    'pulses_per_block'      : 9,

                    'fft_filter'            : (-9.289,9.78,-9.78,9.289),
                    'fft_interpolate'       : (-6.684,4.073,-4.073,6.684),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-C', 0.816),
                    'downconvert_shift'     : 0.335, 
                    'parameters'            : (1500, 0.373, 0.899, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'dcs_lpf'               : (1,110), 
                    #'dws_skew'              : (0.15, -0.45, -0.09, 0.98), # downconvert_window_size, skew_1, skew_2 (opt)
                    #'dws_skew'              : (0.24, -0.38, -0.56, -0.47), # downconvert_window_size, skew_1, skew_2 (opt).
                    'dws_skew'              : (0.21, -0.85, 0.43, -0.04), # downconvert_window_size, skew_1, skew_2 (opt).
                    #'dws_skew'              : (0.25, 0.4), 

                    'pulse_train_sigma'     : 3.0,
                    'pulse_start_sigma'     : 25.77,
                    'pulse_start_envelope_sigma' : 13.44,

        }, 



        'LB28-800-I3E-FEC' :{ 
                    'inherit_from'          : 'LB28-800-I3-FEC',
                    'info'                  : 'based on LB28-800-8-2-37-I3E8-FEC  10.0 characters per second, 60.0 bits per second',
                    'extrapolate'           : 'yes',

        }, 


        'LB28-800-I3-VFEC' :{ 
                    'inherit_from'         : 'LB28-800-I3',
                    'info'                  : 'based on LB28-800-8-2-37-I3E8-FEC  10.0 characters per second, 60.0 bits per second',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletFEC,
                    'FEC'                  : ocn.FEC_VITERBI,
                    'fec_params'           : (13 , 5890 , 6271, []),
                    'holographic_decode'   : ocn.HOLOGRAPH_DECODE_NONE,
                    'msg_sections'         : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'             : ocn.MSGTYPE_FIXED_LENGTH,
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 70, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 70, 5, 50),
                     'I3_parameters'        : (0.99, 0.99, 2e-3, 'A-E', 0.205),
                    'extrapolate_seqlen'   : 8,
                    #'extrapolate'           : 'yes',
                    'extrapolate'           : 'no',
                    'downconvert_shift'    : 0.535,
                    'parameters'           : (1500, 0.982, 0.168, 10000, 4, 98, 0.7072, 0.1, 0.1414, 0.01),

        }, 



        'LB28-800-I3E' :{ 
                    'info'                  : 'based on LB28-800-8-2-37-I3E8-FEC  10.0 characters per second, 60.0 bits per second',
                    'inherit_from'          : 'LB28-800-I3',
                    'extrapolate'           : 'yes',
        }, 


        'LB28-800-I3-FC10-VFEC' :{ 
                    'inherit_from'          : 'LB28-800-I3-FC10',
                    'info'                  : 'Viterbi - Filtered Carriers - 10 Hz Wide - 10.0 characters per second, 60.0 bits per second ',
                    'text_encoder'          : self.osmod.mod_2fsk8psk.stringToTripletFEC,

                    'FEC'                   : ocn.FEC_VITERBI,
                    'fec_params'            : (13 , 5890 , 6271, []),

                    'holographic_decode'    : ocn.HOLOGRAPH_DECODE_NONE,
                    'msg_sections'          : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'              : ocn.MSGTYPE_FIXED_LENGTH,
                    'extrapolate_seqlen'    : 8,

                    #'extrapolate'           : 'yes',

        }, 




        'LB28-800-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-800-I3',
                    'info'                  : 'Filtered Carriers - 34 Hz Wide - 10.0 characters per second, 60.0 bits per second ',
                    'carrier_separation'    : 40,

                    
                    #'fft_filter'            : (-7.364,8.739,-8.739,7.364),
                    #'fft_interpolate'       : (-7.759,9.084,-9.084,7.759),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'B-C', 0.915),
                    #'downconvert_shift'     : 0.164, 
                    #'parameters'            : (1500, 0.21, 0.942, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE5,
                    'pulse_train_sigma'     : 12.47,
                    'pulse_start_sigma'     : 9.66,
                    'pulse_start_envelope_sigma' : 18.69,

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 



        'LB28-800-I3-FF38-VC' :{ 
                    'inherit_from'         : 'LB28-800-I3-FF38',
                    'info'                 : 'VFEC with CRC - 60 Hz Wide - 10.0 characters per second, 60.0 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,   -19.82043047077582, 19.118407017544087, 91200], # available, low freq relative center, hi freq relative center

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,   -19.82016140350902, 19.302645614034873, 91200], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,   -19.82016140350902, 19.118407017544087, 91200], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-800-I3-FF38-HFM4' :{  # solve for lowest Pattern first, then solve for downconvert and separation together
                    'inherit_from'         : 'LB28-800-I3-FF38',
                    'info'                  : 'Holographic Frequency Multiplexing  20.0 characters per second, 120.0 bits per second',
                    'FDM'                  : "yes",
                    'FDM_parameters'       : [2, 94.566], #frequency division mutiplexing: multiplier, separation

                    'fft_filter'            : (-14.532,10.774,-10.774,14.532),
                    'fft_interpolate'       : (-4.984,8.222,-8.222,4.984),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-C', 0.767),
                    'downconvert_shift'     : 0.057, 
                    'parameters'            : (1500, 0.36, 1.0, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'pulse_train_sigma'     : 12.47,
                    #'pulse_start_sigma'     : 9.66,
                    #'pulse_start_envelope_sigma' : 18.69,


        }, 


        'LB28-800-I3-FF38' :{ 
                    'inherit_from'          : 'LB28-600-I3-FF40',
                    'info'                  : '10.0 characters per second, 60.0 bits per second',
                    'carrier_separation'    : 38,
                    'symbol_block_size'     : 800,
                    'pulses_per_block'      : 8,

                    'fft_filter'            : (-12.114,11.057,-11.057,12.114),
                    'fft_interpolate'       : (-5.928,7.615,-7.615,5.928),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-B', 0.119),
                    'downconvert_shift'     : 0.209, 
                    'parameters'            : (1500, 0.328, 0.995, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'dcs_lpf'               : (1,110), 
                    #'dws_skew'              : (0.15, -0.45, -0.09, 0.98), # downconvert_window_size, skew_1, skew_2 (opt)
                    #'dws_skew'              : (0.24, -0.38, -0.56, -0.47), # downconvert_window_size, skew_1, skew_2 (opt). # 14/100 vs 10/100
                    'dws_skew'              : (0.21, -0.85, 0.43, -0.04), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

                    #'pulse_train_sigma'     : 3.0,
                    #'pulse_start_sigma'     : 25.77,
                    #'pulse_start_envelope_sigma' : 13.44,

                    'pulse_train_sigma'     : 12.47,
                    'pulse_start_sigma'     : 9.66,
                    'pulse_start_envelope_sigma' : 18.69,

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.995960000000196, 20.004039999999804, 51200], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-800-I3-FF25-HFM4' :{ 
                    'inherit_from'         : 'LB28-800-I3-FF25',
                    'info'                  : 'Holographic Frequency Multiplexing - 4 Carriers. 20 characters per second, 120.0 bits per second',
                    'FDM'                  : "yes",
                    'FDM_parameters'       : [2, 50.0], #frequency division mutiplexing: multiplier, separation

                    'fft_filter'            : (-10.859,9.86,-9.86,10.859),
                    'fft_interpolate'       : (-4.72,7.018,-7.018,4.72),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.456),
                    'downconvert_shift'     : 0.653, 
                    'parameters'            : (1500, 0.051, 0.993, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 


        }, 



        'LB28-800-I3-FF25-VCE' :{ 
                    'inherit_from'         : 'LB28-800-I3-FF25',
                    'info'                 : 'VFEC with CRC and Extrapolate - 10Hz Wide - 2.5 characters per second, 15 bits per second. ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'rotation_table_name'  : 'LB28-800-I3-FF25',

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -8.004399999999805, 11.304399999999987, 80000], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-800-I3-FF25-VC' :{ 
                    'inherit_from'         : 'LB28-800-I3-FF25',
                    'info'                 : 'VFEC with CRC - 68 Hz Wide - 6.66 characters per second, 40.0 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -10.304039999999759, 9.10403999999994, 80000], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -8.004399999999805, 11.304399999999987, 80000], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-800-I3-FF25' :{ 
                    'inherit_from'          : 'LB28-800-I3',
                    'info'                  : 'Filtered Carriers - 34 Hz Wide - 10.0 characters per second, 60.0 bits per second ',
                    'carrier_separation'    : 25,

                    'fft_filter'            : (-13.887,9.711,-9.711,13.887),
                    'fft_interpolate'       : (-4.044,5.2,-5.2,4.044),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-C', 0.971),
                    'downconvert_shift'     : 0.113, 
                    'parameters'            : (1500, 0.815, 0.943, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE5,

                    'dcs_lpf'               : (1,110), 
                    'dws_skew'              : (0.21, -0.85, 0.43, -0.04), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

                    'pulse_train_sigma'     : 12.47,
                    'pulse_start_sigma'     : 9.66,
                    'pulse_start_envelope_sigma' : 18.69,

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -9.995960000000196, 11.245960000000196, 0], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -9.995960000000196, 10.004039999999804, 0], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-800-I3-FF20-HFM4' :{ 
                    'inherit_from'         : 'LB28-800-I3-FF20',
                    'info'                  : 'Holographic Frequency Multiplexing - 4 Carriers. 20 characters per second, 120.0 bits per second',
                    'FDM'                  : "yes",
                    'FDM_parameters'       : [2, 40.0], #frequency division mutiplexing: multiplier, separation

                    #'fft_filter'            : (-5.349,4.645,-4.645,5.349),
                    #'fft_interpolate'       : (-7.457,5.524,-5.524,7.457),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.141),
                    #'downconvert_shift'     : 0.469, 
                    #'parameters'            : (1500, 0.477, 0.84, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'fft_filter'            : (-5.349,4.645,-4.645,5.349),
                    'fft_interpolate'       : (-4.875,6.293,-6.293,4.875),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-E', 0.776),
                    'downconvert_shift'     : 0.062, 
                    'parameters'            : (1500, 0.896, 0.91, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 



        'LB28-800-I3-FF20-VC' :{ 
                    'inherit_from'         : 'LB28-800-I3-FF20',
                    'info'                 : 'VFEC with CRC - 68 Hz Wide - 6.66 characters per second, 40.0 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -10.304039999999759, 9.795960000000377, 0], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-800-I3-FF20' :{ 
                    'inherit_from'          : 'LB28-800-I3-FF25',
                    'info'                  : 'Filtered Carriers - 34 Hz Wide - 10.0 characters per second, 60.0 bits per second ',
                    'carrier_separation'    : 20,

                    'fft_filter'            : (-15.885,4.605,-4.605,15.885),
                    'fft_interpolate'       : (-5.779,5.742,-5.742,5.779),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-C', 0.971),
                    'downconvert_shift'     : 0.201, 
                    #'parameters'            : (1500, 0.21, 0.942, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -9.995960000000196, 11.245960000000196, 0], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -9.995960000000196, 10.004039999999804, 0], # available, low freq relative center, hi freq relative center

        }, 




        'LB28-800-I3-FC16' :{ 
                    'inherit_from'          : 'LB28-800-I3',
                    'info'                  : 'Filtered Carriers - 34 Hz Wide - 10.0 characters per second, 60.0 bits per second ',
                    'carrier_separation'    : 16,

                    
                    'fft_filter'            : (-7.364,8.739,-8.739,7.364),
                    'fft_interpolate'       : (-7.759,9.084,-9.084,7.759),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-C', 0.915),
                    'downconvert_shift'     : 0.164, 
                    'parameters'            : (1500, 0.21, 0.942, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE5,
                    'pulse_train_sigma'     : 12.47,
                    'pulse_start_sigma'     : 9.66,
                    'pulse_start_envelope_sigma' : 18.69,

                    #Filter carriers
                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -14, 4, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -14, 4, 50),
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -17, 4, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, -17, 4, 50),

        }, 



        # bypass for now
        'LB28-800-I3-FC10' :{ 
                    'inherit_from'          : 'LB28-800-I3',
                    'info'                  : 'Filtered Carriers - 10Hz Wide - 10.0 characters per second, 60.0 bits per second ',
                    'carrier_separation'    : 10,

                    'fft_filter'            : (-6.27,6.39,-6.39,6.27),
                    'fft_interpolate'       : (-4.79,6.01,-6.01,4.79),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-C', 0.249),
                    'downconvert_shift'     : 0.247, 
                    'parameters'            : (1500, 0.338, 0.864, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'rotation_increments'   : 10,
                    #'extrapolate'           : 'yes',
                    #'pulse_train_sigma'     : 11.09,
                    #'pulse_start_sigma'     : 10.73,
                    #'pulse_start_envelope_sigma' : 5.99,

                    #Filter carriers
                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 4, 50), #0.19
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 4, 50),
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 1, 50), #0.16
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 1, 50),

        }, 




        'LB28-800-I3' :{ 
                    'inherit_from'          : 'LB28-I3-BASE',
                    'info'                  : 'based on LB28-800-8-2-37-I3E8-FEC  10.0 characters per second, 60.0 bits per second',
                    'symbol_wave_function'  : self.osmod.mod_2fsk8psk.eighths_symbol_wave_function,
                    'symbol_block_size'     : 800,
                    'pulses_per_block'      : 8,
                    'fft_filter'            : (-20, 16, -16, 20),
                    'fft_interpolate'       : (-3, 2, -2, 3),
                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 68, 5, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 68, 5, 50),
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 85, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 85, 5, 50),

                    #'pulse_train_sigma'    : 12.33,
                    #'pulse_train_sigma'     : 13.36,
                    'pulse_train_sigma'     : 11.09,
                    #'pulse_start_sigma'     : 24.47,
                    'pulse_start_sigma'     : 10.73,
                    #'pulse_start_envelope_sigma' : 17.7,
                    'pulse_start_envelope_sigma' : 5.99,

                    'downconvert_shift'    : 0.086,

                    # TEST CODE ONLY
                    #'I3_offsets_type'      : ocn.OFFSETS_MSGLEN_SPECIFIC,
                    #'pattern_by_msglen'    : {'16':('A-E', 0.298), '32':('B-B', 0.461), '64':('B-B', 0.461), '128':('A-A', 0.153), '256':('B-B', 0.366), '512':('B-B', 0.461)},

                    'persistent_search'     : (1, 0.95, -0.002, "yes"), #hi range, lo range, inc, scan entire range
                    #'persistent_search'     : (1, 0.90, -0.002, "yes"), #hi range, lo range, inc, scan entire range
                    #'persistent_search'     : (1, 0.80, -0.002, "yes"), #hi range, lo range, inc, scan entire range

                    'I3_parameters'         : (0.99, 0.99, 2e-3, 'C-E', 0.209), 
                    'parameters'            : (1500, 0.115, 0.028, 10000, 4, 98, 0.7072, 0.1, 0.1414, 0.01),

        }, 




        'LB28-700-I3-FF38-VC' :{ 
                    'inherit_from'         : 'LB28-700-I3-FF38',
                    'info'                 : 'VFEC with CRC - 61.6 Hz Wide - 11.4 characters per second, 68.6 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.49011428571407, 18.63297142857118, 70000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -14.861542857142695, 21.48131428571446, 70000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -14.861542857142695, 18.632640545850563, 70000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -14.861542857142695, 18.629755424570476, 70000], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -16.746254636591175, 17.338958395990176, 79800], # available, low freq relative center, hi freq relative center

        }, 




        'LB28-700-I3-FF38' :{ 
                    'inherit_from'          : 'LB28-600-I3-FF40',
                    'info'                  : '61.6 Hz Wide - 11.4 characters per second, 68.6 bits per second',
                    'carrier_separation'    : 38,
                    'symbol_block_size'     : 700,
                    'pulses_per_block'      : 7,

                    'fft_filter'            : (-15.948,16.756,-16.756,15.948),
                    'fft_interpolate'       : (-6.746,5.081,-5.081,6.746),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.51),
                    'downconvert_shift'     : 0.674, 
                    'parameters'            : (1500, 0.021, 0.939, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'dcs_lpf'               : (1,110), 
                    #'dws_skew'              : (0.21, -0.85, 0.43, -0.04), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100
                    'dws_skew'              : (0.22, -0.24, -0.07, 0.85), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

                    'pulse_train_sigma'     : 3.0,
                    'pulse_start_sigma'     : 25.77,
                    'pulse_start_envelope_sigma' : 13.44,

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.138817142857533, 18.218325714285356, 44800], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.138817142857533, 18.574763655199376, 44800], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.138817142857533, 18.567388571428637, 44800], # available, low freq relative center, hi freq relative center

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.138457142857533, 18.575828571428247, 44800], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.138457142857533, 18.567028571428636, 44800], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.138817142857533, 18.575468571428246, 44800], # available, low freq relative center, hi freq relative center

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.138457142857533, 18.567846976029614, 44800], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.138457142857533, 18.571833772728723, 44800], # available, low freq relative center, hi freq relative center

        }, 


        'LB28-700-I3-FF25' :{ 
                    'inherit_from'          : 'LB28-700-I3-FF38',
                    'carrier_separation'    : 25,

        }, 




        'LB28-700-I3-FF20-HFM4' :{ 
                    'inherit_from'         : 'LB28-700-I3-FF20',
                    'info'                  : 'Holographic Frequency Multiplexing - 4 Carriers. 22.8 characters per second, 137.2 bits per second',
                    'FDM'                  : "yes",
                    'FDM_parameters'       : [2, 40.0], #frequency division mutiplexing: multiplier, separation

                    #'fft_filter'            : (-5.349,4.645,-4.645,5.349),
                    #'fft_interpolate'       : (-7.457,5.524,-5.524,7.457),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.141),
                    #'downconvert_shift'     : 0.469, 
                    #'parameters'            : (1500, 0.477, 0.84, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 


        'LB28-700-I3-FF20' :{ 
                    'inherit_from'          : 'LB28-700-I3-FF38',
                    'carrier_separation'    : 20,
                    'info'                 : '--- ',

                    'fft_filter'            : (-20.868,8.306,-8.306,20.868),
                    'fft_interpolate'       : (-15.803,10.765,-10.765,15.803),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-B', 0.914),
                    'downconvert_shift'     : 0.81, 
                    'parameters'            : (1500, 0.317, 0.898, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 



        'LB28-700-I3-FF16' :{ 
                    'inherit_from'          : 'LB28-700-I3-FF38',
                    'carrier_separation'    : 16,

        }, 


        'LB28-600-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'symbol_block_size'     : 600,
                    'pulses_per_block'      : 6,
                    'carrier_separation'    : 40,

                    'fft_filter'            : (-3.683,6.816,-6.816,3.683),
                    'fft_interpolate'       : (-3.57,3.367,-3.367,3.57),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-D', 0.886),
                    'downconvert_shift'     : 0.083, 
                    'parameters'            : (1500, 0.789, 0.67, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'pulse_train_sigma'     : 14.9,
                    'pulse_start_sigma'     : 21.8,
                    'pulse_start_envelope_sigma' : 17.54,

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE5,

                    #'receive_pre_filter'    : ocn.RCV_PRE_FILTER_DISABLE,

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 


        'LB28-600-I3-FF38-VC' :{ 
                    'inherit_from'         : 'LB28-600-I3-FF38',
                    'info'                 : 'VFEC with CRC - 60 Hz Wide - 8.5 characters per second, 51.2 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'fft_filter'            : (-16.11,15.761,-15.761,16.11),
                    'fft_interpolate'       : (-3.802,10.931,-10.931,3.802),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.61),
                    'downconvert_shift'     : 0.24, 
                    'parameters'            : (1500, 0.148, 0.701, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 


                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -20.662626666666938, 15.07070666666641, 60000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -14.671066666666547, 21.595600000000104, 60000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -23.98100818713442, 15.09051689764533, 68400], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -23.97889365850233, 15.08331929824567, 68400], # available, low freq relative center, hi freq relative center
        }, 


        'LB28-600-I3-FF38-HFM4' :{ 
                    'inherit_from'         : 'LB28-600-I3-FF38',
                    'info'                  : 'Holographic Frequency Multiplexing - 4 Carriers. 26.66 characters per second, 160.0 bits per second',
                    'FDM'                  : "yes",
                    'FDM_parameters'       : [2, 80.0], #frequency division mutiplexing: multiplier, separation

                    'fft_filter'            : (-15.988,16.242,-16.242,15.988),
                    'fft_interpolate'       : (-3.373,10.125,-10.125,3.373),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-D', 0.448),
                    'downconvert_shift'     : 0.413, 
                    'parameters'            : (1500, 0.039, 0.954, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'dws_skew'              : (0.22, -0.24, -0.07, 0.85), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

        }, 


        'LB28-600-I3-FF38' :{ 
                    'inherit_from'          : 'LB28-600-I3-FC38',
                    'info'                  : '13.33 characters per second, 80.0 bits per second',

                    'fft_filter'            : (-15.002,15.052,-15.052,15.002),
                    'fft_interpolate'       : (-9.962,4.368,-4.368,9.962),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.542),
                    'downconvert_shift'     : 0.123, 
                    'parameters'            : (1500, 0.363, 0.798, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    #'tx_filter'             : (ocn.FILTER_FFT_SUBSET, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    #'rx_filter'             : (ocn.FILTER_FFT_SUBSET, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    #'pulse_train_sigma'     : 3.0,
                    #'pulse_start_sigma'     : 25.77,
                    #'pulse_start_envelope_sigma' : 13.44,

                    'persistent_search'     : (1, 0.95, -0.001, "yes"), #hi range, lo range, inc, scan entire range

                    'pulse_train_sigma'     : 24.64,
                    'pulse_start_sigma'     : 22.46,
                    'pulse_start_envelope_sigma' : 23.28,

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -21.67070666666632, 14.58737333333329, 38400], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -20.620600000000195, 14.995600000000195, 38400], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -21.67106666666632, 14.58773333333329, 38400], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -20.620600000000195,  14.997422255563833, 38400], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -20.620600000000195,  15.004399999999805, 38400], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -20.620600000000195,  14.995600000000195, 38400], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-600-I3-FC38-FR' :{ # FIXED ROTATION
                    'inherit_from'          : 'LB28-600-I3-FC38',
                    'info'                  : '16.66 characters per second, 100 bits per second',

                    'phase_rotation'       : (1, 3),
                    'phase_align'          : 'fixed_rotation',

        }, 



        'LB28-600-I3-FC38' :{ 
                    'inherit_from'          : 'LB28-1600-I3',
                    'info'                  : '13.33 characters per second, 80.0 bits per second',
                    'carrier_separation'    : 38,
                    'symbol_block_size'     : 600, #300, #540, #600,
                    'pulses_per_block'      : 6,

                    'fft_filter'            : (-15.002,15.052,-15.052,15.002),
                    'fft_interpolate'       : (-9.962,4.368,-4.368,9.962),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.542),
                    'downconvert_shift'     : 0.123, 
                    'parameters'            : (1500, 0.363, 0.798, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,

                    'dcs_lpf'               : (1,110), 
                    #'dws_skew'              : (0.21, -0.85, 0.43, -0.04), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100
                    'dws_skew'              : (0.33, -0.94, 0.48, 0.11), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

                    #'pulse_train_sigma'     : 3.0,
                    #'pulse_start_sigma'     : 25.77,
                    #'pulse_start_envelope_sigma' : 13.44,

                    'pulse_train_sigma'     : 12.47,
                    'pulse_start_sigma'     : 9.66,
                    'pulse_start_envelope_sigma' : 18.69,


                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 87, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 87, 5, 50),


        }, 


        'LB28-600-I3-FF25-HFM4' :{ 
                    'inherit_from'         : 'LB28-600-I3-FF25',
                    'info'                  : 'Holographic Frequency Multiplexing - 4 Carriers. 20 characters per second, 120.0 bits per second',
                    'FDM'                  : "yes",
                    'FDM_parameters'       : [2, 54], #frequency division mutiplexing: multiplier, separation

                    'fft_filter'            : (-10.844,3.585,-3.585,10.844),
                    'fft_interpolate'       : (-8.103,3.849,-3.849,8.103),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-E', 0.131),
                    'downconvert_shift'     : 0.707, 
                    'parameters'            : (1500, 0.312, 0.836, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'dws_skew'              : (0.22, -0.24, -0.07, 0.85), 
                    'dws_skew'              : (0.22, 0.56, -0.67, -0.55), 
                    #'dws_skew'              : (0.33, -0.94, 0.48, 0.11),

        }, 

        'LB28-600-I3-FF25' :{ 
                    'inherit_from'          : 'LB28-600-I3-FF38',
                    'info'                  : '--- ',
                    'carrier_separation'    : 25,

                    'fft_filter'            : (-18.067,9.591,-9.591,18.067),
                    'fft_interpolate'       : (-9.713,3.336,-3.336,9.713),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-B', 0.216),
                    'downconvert_shift'     : 0.217, 
                    'parameters'            : (1500, 0.804, 0.766, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 



        'LB28-560-I3-FF42-VC' :{ 
                    'inherit_from'         : 'LB28-560-I3-FF42',
                    'info'                 : 'VFEC with CRC - 61.6 Hz Wide - 11.4 characters per second, 68.6 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.717271830814752,  19.710245714285747, 0], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.717271760797303,  19.709885714285747, 56000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -24.290114285714253,  16.13862278426768, 56000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -25.718685714285584,  16.14115981852615, 63840], # available, low freq relative center, hi freq relative center

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -25.810136340852296,  16.161013533834648, 63840], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-560-I3-FF42' :{ 
                    'inherit_from'          : 'LB28-560-I3-FF38',
                    'info'                  : '61.6 Hz Wide - 11.4 characters per second, 68.6 bits per second',
                    'carrier_separation'    : 42,

                    'fft_filter'            : (-18.088,11.965,-11.965,18.088),
                    'fft_interpolate'       : (-14.132,6.041,-6.041,14.132),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-D', 0.855),
                    'downconvert_shift'     : 0.994, 
                    'parameters'            : (1500, 0.308, 0.973, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'pulse_train_sigma'     : 12.47,
                    'pulse_start_sigma'     : 9.66,
                    'pulse_start_envelope_sigma' : 18.69,

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -23.218325714285584,  16.067388571428637, 35840], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -23.218325714285584,  16.067028571428636, 35840], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -20.986542857142695,  16.069779259100414, 35840], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -21.879399999999805,  16.071205515664587, 35840], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -20.986542857142695,  16.290242857142857, 35840], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -20.986542857142695,  16.067079984281918, 35840], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -21.879399999999805,  16.071882384881746, 35840], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -23.218685714285584,  16.067028571428636, 35840], # available, low freq relative center, hi freq relative center

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -25.718685714285584, 16.147257142856915,  35840], # available, low freq relative center, hi freq relative center

        }, 

        'LB28-560-I3-FF40-HFM4' :{ 
                    'inherit_from'         : 'LB28-560-I3-FF40',
                    'info'                  : 'Holographic Frequency Multiplexing - 4 Carriers. 16.66 characters per second, 100.0 bits per second',
                    'FDM'                  : "yes",
                    'FDM_parameters'       : [2, 100.0], #frequency division mutiplexing: multiplier, separation

        }, 


        'LB28-560-I3-FF40' :{ 
                    'inherit_from'          : 'LB28-560-I3-FF38',
                    'info'                  : '61.6 Hz Wide - 11.4 characters per second, 68.6 bits per second',
                    'carrier_separation'    : 40,

                    'fft_filter'            : (-15.69,13.686,-13.686,15.69),
                    'fft_interpolate'       : (-5.3,11.025,-11.025,5.3),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-E', 0.6),
                    'downconvert_shift'     : 0.632, 
                    'parameters'            : (1500, 0.861, 0.865, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'dws_skew'              : (0.22, 0.38, 0.03, -0.25),

        }, 


        'LB28-560-I3-FF38' :{ 
                    'inherit_from'          : 'LB28-700-I3-FF38',
                    'info'                  : '61.6 Hz Wide - 11.4 characters per second, 68.6 bits per second',
                    'symbol_block_size'     : 560,

                    'fft_filter'            : (-20.693,15.518,-15.518,20.693),
                    'fft_interpolate'       : (-8.595,13.158,-13.158,8.595),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-E', 0.531),
                    'downconvert_shift'     : 0.999, 
                    'parameters'            : (1500, 0.95, 0.943, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'persistent_search'     : (1, 0.95, -0.001, "yes"), #hi range, lo range, inc, scan entire range

                    #'pulse_train_sigma'     : 24.64,
                    #'pulse_start_sigma'     : 22.46,
                    #'pulse_start_envelope_sigma' : 23.28,

                    #'pulse_train_sigma'     : 12.47,
                    #'pulse_start_sigma'     : 9.66,
                    #'pulse_start_envelope_sigma' : 18.69,

                    #'pulse_train_sigma'     : 3.0,
                    #'pulse_start_sigma'     : 25.77,
                    #'pulse_start_envelope_sigma' : 13.44,

        }, 


        'LB28-560-I3-FF35' :{ 
                    'inherit_from'          : 'LB28-560-I3-FF38',
                    'info'                  : '61.6 Hz Wide - 11.4 characters per second, 68.6 bits per second',
                    'carrier_separation'    : 35,
                    'symbol_block_size'     : 560,

                    'fft_filter'            : (-20.615,12.531,-12.531,20.615),
                    'fft_interpolate'       : (-8.434,8.918,-8.918,8.434),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'D-E', 0.109),
                    'downconvert_shift'     : 0.443, 
                    'parameters'            : (1500, 0.691, 0.768, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 
                    #'dws_skew'              : (0.22, -0.24, -0.07, 0.85),

                    'dcs_lpf'               : (1,110), 
                    'dws_skew'              : (0.22, 0.38, 0.03, -0.25),

        }, 


        'LB28-560-I3-FF25' :{ 
                    'inherit_from'          : 'LB28-560-I3-FF38',
                    'info'                  : '61.6 Hz Wide - 11.4 characters per second, 68.6 bits per second',
                    'carrier_separation'    : 25,

                    'fft_filter'            : (-10.713,4.733,-4.733,10.713),
                    'fft_interpolate'       : (-13.275,8.964,-8.964,13.275),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-B', 0.533),
                    'downconvert_shift'     : 0.571, 
                    'parameters'            : (1500, 0.971, 0.968, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 


        'LB28-540-I3-FC38' :{ 
                    'inherit_from'          : 'LB28-600-I3-FC38',
                    'info'                  : '14.8 characters per second, 88.88 bits per second',
                    'symbol_block_size'     : 540,

                    'fft_filter'            : (-13.435,14.314,-14.314,13.435),
                    'fft_interpolate'       : (-10.814,4.5,-4.5,10.814),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-D', 0.982),
                    'downconvert_shift'     : 0.008, 
                    'parameters'            : (1500, 0.474, 0.703, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 


        'LB28-480-I3-FF38-HFM4' :{ 
                    'inherit_from'         : 'LB28-480-I3-FF38',
                    'info'                  : 'Holographic Frequency Multiplexing - 4 Carriers. 33.2 characters per second, 200.0 bits per second',
                    'FDM'                  : "yes",
                    'FDM_parameters'       : [2, 98.0], #frequency division mutiplexing: multiplier, separation

                    #'FDM_parameters'       : [2, 96.514], #frequency division mutiplexing: multiplier, separation

                    'fft_filter'            : (-6.082,10.896,-10.896,6.082),
                    'fft_interpolate'       : (-3.246,12.081,-12.081,3.246),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-C', 0.041),
                    'downconvert_shift'     : 0.017, 
                    'parameters'            : (1500, 0.278, 0.95, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'dws_skew'              : (0.22, -0.39, -0.86, 0.01),
                    #'dws_skew'              : (0.22, -0.24, -0.07, 0.85), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100
                    #'dws_skew'              : (0.22, -0.13, -0.2, -0.34),

        }, 





        'LB28-480-I3-FF38-VC' :{ 
                    'inherit_from'         : 'LB28-480-I3-FF38',
                    'info'                 : 'VFEC with CRC - 61.6 Hz Wide - 11.4 characters per second, 68.6 bits per second ',
                    'text_encoder'         : self.osmod.mod_2fsk8psk.stringToTripletSegmentedFEC,
                    'text_decoder'         : self.osmod.demod_2fsk8psk.displayTextFromIntlistSegmentedFEC,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    'fft_filter'            : (-5.989,10.891,-10.891,5.989),
                    'fft_interpolate'       : (-5.014,12.016,-12.016,5.014),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-E', 0.813),
                    'downconvert_shift'     : 0.732, 
                    'parameters'            : (1500, 0.667, 0.611, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 


                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -20.67020325081262,   16.328933333333453, 48000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -17.171066666666547, 18.837733333333063, 48000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -20.671066666666547, 15.17106666666632, 48000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -18.999832958239494, 16.995600000000195, 48000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -20.671066666666547, 15.17106666666632, 48000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -18.995600000000195, 17.337733333333063, 48000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -20.671066666666547, 15.50338014503609, 48000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -20.671066666666547, 15.504399999999805, 48000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -18.999944986246646,  17.337733333333063, 48000], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -20.671066666666547,  15.17106666666632, 48000], # available, low freq relative center, hi freq relative center

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -16.086271345029218, 18.85524912280721,  54720], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -18.416652631579154, 16.36986900584816,  54720], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -18.416652631579154, 16.95466432748549,  54720], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-480-I3-FF38' :{ 
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '16.66 characters per second, 100 bits per second',

                    #'dws_skew'              : (0.22, -0.24, -0.07, 0.85), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

                    'fft_filter'            : (-7.694,8.939,-8.939,7.694),
                    'fft_interpolate'       : (-6.631,11.252,-11.252,6.631),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-E', 0.251),
                    'downconvert_shift'     : 0.439, 
                    'parameters'            : (1500, 0.252, 0.44, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 
                    'dws_skew'              : (0.22, -0.39, -0.86, 0.01),

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -16.66226666666671,   18.745600000000195, 30720], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -16.66226666666671,   18.754399999999805, 30720], # available, low freq relative center, hi freq relative center

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 


        'LB28-480-I3-FC38' :{ 
                    'inherit_from'          : 'LB28-600-I3-FC38',
                    'info'                  : '16.66 characters per second, 100 bits per second',
                    'symbol_block_size'     : 480,

                    'fft_filter'            : (-4.246,12.497,-12.497,4.246),
                    'fft_interpolate'       : (-10.859,6.603,-6.603,10.859),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-D', 0.217),
                    'downconvert_shift'     : 0.071, 
                    'parameters'            : (1500, 0.579, 0.999, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 



        'LB28-480-I3-FC25' :{ 
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '16.66 characters per second, 100 bits per second',
                    'carrier_separation'    : 25,

                    'fft_filter'            : (-16.948,15.802,-15.802,16.948),
                    'fft_interpolate'       : (-15.331,4.182,-4.182,15.331),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-C', 0.208),
                    'downconvert_shift'     : 0.242, 
                    'parameters'            : (1500, 0.049, 0.919, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 



        'LB28-480-I3-FF25' :{ 
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '16.66 characters per second, 100 bits per second',
                    'carrier_separation'    : 25,

                    'fft_filter'            : (-11.578,5.079,-5.079,11.578),
                    'fft_interpolate'       : (-8.503,7.679,-7.679,8.503),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.037),
                    'downconvert_shift'     : 0.248, 
                    'parameters'            : (1500, 0.419, 0.476, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 
                    'dws_skew'              : (0.22, -0.39, -0.86, 0.01),

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -16.66262666666671, 8.850126666666938, 0], # available, low freq relative center, hi freq relative center

        }, 



        'LB28-480-I3-FF20-HFM4' :{ 
                    'inherit_from'         : 'LB28-480-I3-FF20',
                    'info'                  : 'Holographic Frequency Multiplexing - 4 Carriers. 33.2 characters per second, 200.0 bits per second',
                    'FDM'                  : "yes",
                    'FDM_parameters'       : [2, 54.0], #frequency division mutiplexing: multiplier, separation

                    #'fft_filter'            : (-6.082,10.896,-10.896,6.082),
                    #'fft_interpolate'       : (-3.246,12.081,-12.081,3.246),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'C-C', 0.041),
                    #'downconvert_shift'     : 0.017, 
                    #'parameters'            : (1500, 0.278, 0.95, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 


        'LB28-480-I3-FF20' :{ 
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '16.66 characters per second, 100 bits per second',
                    'carrier_separation'    : 20,

                    'fft_filter'            : (-13.041,4.581,-4.581,13.041),
                    'fft_interpolate'       : (-14.804,3.577,-3.577,14.804),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'C-E', 0.07),
                    'downconvert_shift'     : 0.285, 
                    'parameters'            : (1500, 0.082, 0.641, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 
                    'dws_skew'              : (0.22, -0.39, -0.86, 0.01),

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

                    #'dws_skew'              : (0.22, -0.24, -0.07, 0.85), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100

        }, 



        'LB28-420-I3-FF38-48K' :{ 
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '48k Simulation Only - 16.66 characters per second, 100 bits per second',
                    'carrier_separation'    : 38,
                    'sample_rate'           : 48000,
                    'symbol_block_size'     : 420 * 6,
                    'pulses_per_block'      : 18,

                    'fft_filter'            : (-14.035,5.454,-5.454,14.035),
                    'fft_interpolate'       : (-6.024,10.916,-10.916,6.024),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-B', 0.936),
                    'downconvert_shift'     : 0.222, 
                    'parameters'            : (1500, 0.619, 0.916, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 




        'LB28-360-I3-FF50-48K' :{ 
                    'inherit_from'          : 'LB28-360-I3-FF38-48K',
                    'info'                  : '48k Simulation Only - 22.22 characters per second, 133.3 bits per second',
                    'carrier_separation'    : 50,

                    'fft_filter'            : (-22.394,19.823,-19.823,22.394),
                    'fft_interpolate'       : (-14.98,21.191,-21.191,14.98),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'D-D', 0.143),
                    'downconvert_shift'     : 0.098, 
                    'parameters'            : (1500, 0.642, 0.456, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 



        'LB28-360-I3-FF45-48K' :{ 
                    'inherit_from'          : 'LB28-360-I3-FF50-48K',
                    'info'                  : '48k Simulation Only - 22.22 characters per second, 133.3 bits per second',
                    'carrier_separation'    : 45,
        }, 



        'LB28-360-I3-FF38-48K' :{ 
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '48k Simulation Only - 22.22 characters per second, 133.3 bits per second',
                    'carrier_separation'    : 38,
                    'sample_rate'           : 48000,
                    'symbol_block_size'     : 360 * 6,
                    'pulses_per_block'      : 18,

                    'fft_filter'            : (-16.433,6.177,-6.177,16.433),
                    'fft_interpolate'       : (-19.555,17.512,-17.512,19.555),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'D-E', 1.0),
                    'downconvert_shift'     : 0.611, 
                    'parameters'            : (1500, 0.801, 0.678, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 


        'LB28-360-I3-FF25-48K' :{ #0.09 to 0.20 BER
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '48k Simulation Only - 22.22 characters per second, 133.3 bits per second',
                    'carrier_separation'    : 25,
                    'sample_rate'           : 48000,
                    'symbol_block_size'     : 360 * 6,
                    'pulses_per_block'      : 18,

                    'fft_filter'            : (-16.739,9.999,-9.999,16.739),
                    'fft_interpolate'       : (-16.285,11.957,-11.957,16.285),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.553),
                    'downconvert_shift'     : 0.624, 
                    'parameters'            : (1500, 0.175, 0.425, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 


        'LB28-360-I3-FF20-48K' :{ 
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '48k Simulation Only - 22.22 characters per second, 133.3 bits per second',
                    'carrier_separation'    : 20,
                    'sample_rate'           : 48000,
                    'symbol_block_size'     : 360 * 6,
                    'pulses_per_block'      : 18,

                    #'fft_filter'            : (-16.739,9.999,-9.999,16.739),
                    #'fft_interpolate'       : (-16.285,11.957,-11.957,16.285),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.553),
                    #'downconvert_shift'     : 0.624, 
                    #'parameters'            : (1500, 0.175, 0.425, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 


        'LB28-300-I3-FF50-48K' :{ 
                    'inherit_from'          : 'LB28-300-I3-FF38-48K',
                    'info'                  : '88 Hz wide - 26.66 characters per second, 160 bits per second',
                    'carrier_separation'    : 50,

                    'fft_filter'            : (-18.894,7.418,-7.418,18.894),
                    'fft_interpolate'       : (-9.203,17.251,-17.251,9.203),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-C', 0.171),
                    'downconvert_shift'     : 0.546, 
                    #'parameters'            : (1500, 0.815, 0.58, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 


        'LB28-300-I3-FF38-48K' :{ 
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '48k Simulation Only - 22.22 characters per second, 133.3 bits per second',
                    'carrier_separation'    : 38,
                    'sample_rate'           : 48000,
                    'symbol_block_size'     : 300 * 6,
                    'pulses_per_block'      : 18,

                    'fft_filter'            : (-19.007,8.295,-8.295,19.007),
                    'fft_interpolate'       : (-20.688,18.398,-18.398,20.688),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-C', 0.308),
                    'downconvert_shift'     : 0.661, 
                    'parameters'            : (1500, 0.815, 0.58, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 


        'LB28-300-I3-FF38-96K' :{ #0.03 to 0.11 BER
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '26.66 characters per second, 166 bits per second',
                    'carrier_separation'    : 38,
                    'sample_rate'           : 96000,
                    'symbol_block_size'     : 300 * 6 * 2,
                    #'pulses_per_block'      : 30,
                    'pulses_per_block'      : 18,

                    'fft_filter'            : (-19.117,7.75,-7.75,19.117),
                    'fft_interpolate'       : (-21.971,11.253,-11.253,21.971),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-C', 0.258),
                    'downconvert_shift'     : 0.093, 
                    'parameters'            : (1500, 0.6, 0.946, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'dws_skew'              : (0.18, -0.96, -0.12, 0.07), #0.02 to 0.15
                    #'dws_skew'              : (0.23, 0.97, 0.05, -0.76), #0.02 to 0.15
                    #'dws_skew'              : (0.22, 0.25, 0.54, -0.2), #0.02 to 0.15

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE7,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,
                    'dcs_lpf'               : (1,110), 
                    'dws_skew'              : (0.33, -0.94, 0.48, 0.11), # downconvert_window_size, skew_1, skew_2 (opt). # 16/100 vs 7/100


                    #'dws_skew'              : (0.36, 0.86, -0.32, 0.0), #0.02 to 0.15
                    #'dws_skew'              : (0.26, -0.14, 0.08, -0.59), #0.05 to 0.15

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 



        'LB28-300-I3-FF25-96K' :{ #0.16 to 0.24 BER
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '48k Simulation Only - 26.66 characters per second, 166 bits per second',
                    'carrier_separation'    : 25,
                    'sample_rate'           : 96000,
                    'symbol_block_size'     : 300 * 6 * 2,
                    #'pulses_per_block'      : 30,
                    'pulses_per_block'      : 6,
                    #'pulses_per_block'      : 7,

                    #'fft_filter'            : (-16.739,9.999,-9.999,16.739),
                    #'fft_interpolate'       : (-16.285,11.957,-11.957,16.285),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'E-E', 0.553),
                    #'downconvert_shift'     : 0.624, 
                    #'parameters'            : (1500, 0.175, 0.425, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 
                    'persistent_search'     : (1, 0.95, -0.001, "yes"), #hi range, lo range, inc, scan entire range


                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 



        'LB28-240-I3-FF50-48K' :{ 
                    'inherit_from'          : 'LB28-240-I3-FF38-48K',
                    'info'                  : '48k Simulation Only - 33.33 characters per second, 200 bits per second',
                    'carrier_separation'    : 50,

                    'fft_filter'            : (-22.931,11.34,-11.34,22.931),
                    'fft_interpolate'       : (-22.56,19.022,-19.022,22.56),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-D', 0.035),
                    'downconvert_shift'     : 0.118, 
                    'parameters'            : (1500, 0.809, 0.63, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

        }, 


        'LB28-240-I3-FF38-48K' :{ 
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '48k Simulation Only - 33.33 characters per second, 200 bits per second',
                    'carrier_separation'    : 38,
                    'sample_rate'           : 48000,
                    'symbol_block_size'     : 240 * 6,
                    'pulses_per_block'      : 18,

                    'fft_filter'            : (-19.007,8.295,-8.295,19.007),
                    'fft_interpolate'       : (-20.688,18.398,-18.398,20.688),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-C', 0.308),
                    'downconvert_shift'     : 0.661, 
                    'parameters'            : (1500, 0.815, 0.58, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 




        'LB28-240-I3-FF38-96K' :{ #0.15 to 0.30 BER
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '48k Simulation Only - 26.66 characters per second, 166 bits per second',
                    'carrier_separation'    : 38,
                    'sample_rate'           : 96000,
                    'symbol_block_size'     : 240 * 6 * 2,
                    'pulses_per_block'      : 24,
                    #'pulses_per_block'      : 18,

                    'fft_filter'            : (-16.713,8.993,-8.993,16.713),
                    'fft_interpolate'       : (-11.502,15.48,-15.48,11.502),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.232),
                    'downconvert_shift'     : 0.445, 
                    'parameters'            : (1500, 0.685, 0.981, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 



        'LB28-240-I3-FF38-144K' :{ # 0.20 to 0.30 BER
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '48k Simulation Only - 33.32 characters per second, 200 bits per second',
                    'carrier_separation'    : 38,
                    'sample_rate'           : 144000,
                    'symbol_block_size'     : 240 * 6 * 3,
                    #'pulses_per_block'      : 24,
                    'pulses_per_block'      : 18,

                    'fft_filter'            : (-16.713,8.993,-8.993,16.713),
                    'fft_interpolate'       : (-11.502,15.48,-15.48,11.502),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.232),
                    'downconvert_shift'     : 0.445, 
                    'parameters'            : (1500, 0.685, 0.981, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #'receive_pre_filter'    : ocn.RCV_PRE_FILTER_DISABLE,
                    #'dws_skew'              : (0.33, -0.94, 0.48, 0.11), # .21 to .35

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 



        'LB28-240-I3-FF38-288K' :{ # 0.12 to 0.25
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '48k Simulation Only - 33.32 characters per second, 200 bits per second',
                    'carrier_separation'    : 38,
                    'sample_rate'           : 288000,
                    'symbol_block_size'     : 240 * 6 * 6,
                    'pulses_per_block'      : 24,

                    #'fft_filter'            : (-16.713,8.993,-8.993,16.713),
                    #'fft_interpolate'       : (-11.502,15.48,-15.48,11.502),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'A-A', 0.232),
                    #'downconvert_shift'     : 0.445, 
                    #'parameters'            : (1500, 0.685, 0.981, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 



        'LB28-180-I3-FF50-48K' :{ 
                    'inherit_from'          : 'LB28-240-I3-FF50-48K',
                    'info'                  : '100 Hz wide - 44.44 characters per second, 266.66 bits per second',
                    'carrier_separation'    : 50,
                    'sample_rate'           : 48000,
                    'symbol_block_size'     : 180 * 6,
                    'pulses_per_block'      : 18,

                    'fft_filter'            : (-21.951,22.507,-22.507,21.951),
                    'fft_interpolate'       : (-17.461,23.11,-23.11,17.461),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-B', 0.535),
                    'downconvert_shift'     : 0.344, 
                    'parameters'            : (1500, 0.141, 0.697, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 




        'LB28-TEST' :{ 
                    'inherit_from'          : 'LB28-480-I3-FC38',
                    'info'                  : '26.66 characters per second, 160 bits per second',
                    'carrier_separation'    : 25, #49, 50, 41

                    #'sample_rate'           : 288000,  #96000, 192000 384000 48000
                    #'symbol_block_size'     : 360 * 6 * 6, #300, 420
                    #'pulses_per_block'      : 48,
                    'sample_rate'           : 144000,  #96000, 192000 384000 48000
                    'symbol_block_size'     : 240 * 6 * 3, #300, 420
                    'pulses_per_block'      : 24,

                    'fft_filter'            : (-16.472,12.073,-12.073,16.472),
                    'fft_interpolate'       : (-12.713,13.927,-13.927,12.713),
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'B-C', 0.721),
                    'downconvert_shift'     : 0.188, 
                    'parameters'            : (1500, 0.362, 0.322, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 
                    'dws_skew'              : (0.22, 0.57, 0.33, -0.16),


                    #'dws_skew'              : (0.22, 0.25, 0.17, 0.85), #0.09 to 0.16
                    #'dws_skew'              : (0.22, 0.37, -0.05, 0.57), #0.09 to 0.16
                    #'dws_skew'              : (0.22, -0.24, 0.35, 0.48), #0.09 to 0.16


                    #'dws_skew'              : (0.22, -0.51, 0.56, 0.2), #0.14 to 0.19
                    #'dws_skew'              : (0.22, 0.94, -0.44, 0.6), #0.11 to 0.2
                    #'dws_skew'              : (0.22, -0.95, 0.38, -0.75),

                    #'symbol_block_size'     : 800 * 6,
                    #'pulses_per_block'      : 8 * 6,
                    #'symbol_block_size'     : 480 * 6,
                    #'pulses_per_block'      : 6 * 6,
                    #'symbol_block_size'     : 480 * 6,
                    #'pulses_per_block'      : 18,
                    #'pulses_per_block'      : 18,

                    'tx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),
                    'rx_filter'             : (ocn.FILTER_FFT, ocn.FILTER_BANDPASS_X2_SIG, 0),

        }, 





        'LB28-400-I3-FC10' :{ 
                    'inherit_from'          : 'LB28-400-I3',
                    'info'                  : 'Filtered Carriers - 10Hz Wide - 10.0 characters per second, 60.0 bits per second ',
                    'carrier_separation'    : 10,
                    #'fft_filter'            : (-5.83, 5.4, -5.4, 5.83),
                    #'fft_interpolate'       : (-6.27, 1.42, -1.42, 6.27),
                    #'I3_parameters'         : (0.99, 0.99, 0.002, 'B-D', 0.042),
                    #'downconvert_shift'     : 0.814, 
                    #'parameters'            : (1500, 0.216, 0.807, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01), 

                    #Filter carriers
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 4, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 1, 4, 50),

        }, 




        'LB28-400-I3' :{ 
                    'inherit_from'          : 'LB28-I3-BASE',
                    'info'                  : '10.0 characters per second, 60.0 bits per second',
                    #'pulses_per_block'      : 8,
                    'pulses_per_block'      : 6,
                    'fft_interpolate'       : (-3, 2, -2, 3),
                    'fft_filter'            : (-20, 16, -16, 20),
                    #'fft_filter'            : (-25, 14, -14, 25),
                    #'fft_filter'            : (-18, 18, -18, 18),
                    #'fft_filter'            : (-20, 20, -20, 20),
                    #'fft_filter'            : (-25, 25, -25, 25),
                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 68, 5, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 68, 5, 50),

                    #'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 75, 5, 50),
                    #'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 75, 5, 50),

                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 150, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 150, 5, 50),

                    'persistent_search'     : (1, 0.95, -0.001, "yes"), #hi range, lo range, inc, scan entire range
                    #'persistent_search'     : (1, 0.93, -0.001, "yes"), #hi range, lo range, inc, scan entire range
                    'symbol_block_size'     : 400,
                    #'downconvert_shift'     : 0.514,
                    #'downconvert_shift'     : 0.595,
                    'downconvert_shift'     : 0.083,
                    #'I3_offsets_type'      : ocn.OFFSETS_MANUAL,
                    #'I3_parameters'         : (0.99, 0.99, 2e-3, 'A-C', 0.701), 
                    #'I3_parameters'         : (0.99, 0.99, 2e-3, 'A-D', 0.418), 
                    #'I3_parameters'         : (0.99, 0.99, 2e-3, 'A-A', 0.008), 
                    #'I3_parameters'         : (0.99, 0.99, 2e-3, 'C-C', 0.387), 
                    #'I3_parameters'         : (0.99, 0.99, 2e-3, 'E-E', 0.804), 
                    'I3_parameters'         : (0.99, 0.99, 2e-3, 'B-D', 0.436), 
                    #'I3_parameters'         : (0.99, 0.99, 2e-3, 'E-E', 0.057), 
                    'extrapolate'           : 'no', #no rotation tables yet!!!
                    #'I3_pulse_shape_type'  : ocn.PULSE_SHAPE_MANUAL,
                    #'parameters'            : (1500, 0.661, 0.063, 10000, 4, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'parameters'            : (1500, 0.481, 0.077, 10000, 4, 98, 0.7072, 0.1, 0.1414, 0.01),
                    #'I3_combine'           : ocn.INTRA_COMBINE_TYPE6,

        }, 


        # define parameter group for use with inclue_params
        'FEC_VITERBI_PARAM_GROUP' :{ 
                    'FEC'                  : ocn.FEC_VITERBI,
                    'fec_params'           : (13 , 5890 , 6271, []),
                    'msg_sections'         : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'             : ocn.MSGTYPE_FIXED_LENGTH,
                    'extrapolate_seqlen'   : 8,
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_MULTI_HIGH, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  
        }, 


        'FEC_VITERBI_2_PARAM_GROUP' :{ 
                    'FEC'                  : ocn.FEC_VITERBI,
                    'fec_params'           : (16 , 32296 , 60585 , []),
                    'msg_sections'         : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'             : ocn.MSGTYPE_FIXED_LENGTH,
                    'extrapolate_seqlen'   : 8,
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_MULTI_HIGH, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  
        }, 



        'FEC_VITERBI_3_PARAM_GROUP' :{ 
                    'FEC'                  : ocn.FEC_VITERBI,
                    'fec_params'           : (16 , 35611 , 54909 , []), # excellent
                    'msg_sections'         : (8,0,48), #init sequence length, msg ID length, message length
                    'msg_type'             : ocn.MSGTYPE_FIXED_LENGTH,
                    'extrapolate_seqlen'   : 8,
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_MULTI_HIGH, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  
        }, 



        'FEC_VITERBI_4_PARAM_GROUP' :{ 
                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'fec_params'           : (11 , 861 , 2 , [0,1,1,1]), # 6 of 20 low distortion
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_MULTI_HIGH, 8, 16),      # enable, encode crc_segment_size, decode crc_segment_size  
        }, 

        'FEC_VITERBI_5_PARAM_GROUP' :{ 
                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'fec_params'           : (12 , 1423 , 16 , [1,1,0,1]), # 2 of 20
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_MULTI_HIGH, 8, 16),      # enable, encode crc_segment_size, decode crc_segment_size  
        }, 

        'FEC_VITERBI_6_PARAM_GROUP' :{ 
                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'fec_params'           : (11, 861, 2, [0,1,1,1]), # 3 of 10 with low decode distortion
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_MULTI_HIGH, 8, 16),      # enable, encode crc_segment_size, decode crc_segment_size  
        }, 

        'FEC_VITERBI_7_PARAM_GROUP' :{ 
                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'fec_params'           : (19, 93986, 444204, [0,1,1,1]), # 6 of 10 but decode distortion
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_MULTI_HIGH, 8, 16),      # enable, encode crc_segment_size, decode crc_segment_size  
        }, 







        'LB28-I3-BASE' :{ 


                    'encoder_callback'      : self.osmod.mod_2fsk8psk.encoder_8psk_callback,
                    'decoder_callback'      : self.osmod.demod_2fsk8psk.demodulate_2fsk_8psk,
                    'text_encoder'          : self.osmod.mod_2fsk8psk.stringToTriplet,
                    'text_decoder'          : self.osmod.demod_2fsk8psk.displayTextFromIntlist,

                    'mode_selector'         : ocn.OSMOD_MODEM_8FSK,
                    'sample_rate'           : 8000,
                    'parameters'            : (1500, 0.822, 0.997, 10000, 8, 98, 0.7072, 0.1, 0.1414, 0.01),
                    'carrier_separation'    : 37,
                    'num_carriers'          : 2,
                    'detector_function'     : 'mode',
                    'symbols_per_block'     : 1,  # per carrier!
                    'phase_encoding'        : ocn.PHASE_INTRA_TRIPLE,
                    'doppler_adjust'        : ocn.DOPPLER_ADJUST_NONE,
                    'tx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 48, 5, 50),
                    'rx_filter'             : (ocn.FILTER_BUTTERWORTH, ocn.FILTER_BANDPASS, 48, 5, 50),

                    'symbol_wave_function'  : self.osmod.mod_2fsk8psk.sixtyfourths_symbol_wave_function,
                    'modulation_object'     : self.osmod.mod_2fsk8psk,
                    'demodulation_object'   : self.osmod.demod_2fsk8psk,

                    'extraction_points'     : (0.25, 0.75),
                    'phase_extraction'      : ocn.EXTRACT_INTERPOLATE,
                    'baseband_conversion'   : 'I3_rel_exp',
                    'process_debug'         : False,
                    'fft_filter'            : (-2, 2, -2, 2),
                    'fft_interpolate'       : (-2, 2, -2, 2),

                    'I3_combine'            : ocn.INTRA_COMBINE_TYPE9,
                    'I3_extract'            : ocn.INTRA_EXTRACT_TYPE4,
                    'I3_pulse_shape_type'   : ocn.PULSE_SHAPE_MANUAL,
                    'I3_pulse_shape_index'  : 3,
                    'I3_pulse_alignment'    : ocn.I3_STANDINGWAVE_PULSE_1_OF_3,
                    'I3_offsets_type'       : ocn.OFFSETS_MANUAL,
                    'I3_parameters'         : (0.99, 0.99, 0.002, 'A-D', 0.312),

                    'pulse_detection'       : ocn.PULSE_DETECTION_I3,

                    'start_seq'             : '2_of_8',
                    'phase_align'           : 'start_seq',
                    'doppler_pulse_interpolation' : 'Chebyshev',
                    'extrapolate'           : 'no',
                    'extrapolate_seqlen'    : 8,
                    'downconvert_shift'     : 0.53,
        }, 

                 'MODE2' :{ 

                    'info'                  : '1.25 characters per second, 7.5 bits per second',

                 }}

  def getInitializationBlock(self):
    return self.prodmode_initialization_block
