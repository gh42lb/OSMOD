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


                    # with 0 AWGN, 5.0 aperture, TOP 20 6 dp and %4f %4f (20 items)
                    'resample_params_2' :  [(-20.039201731508683, 19.889435044176707), (-19.74856188572926, 20.164294332916143), (-20.039201703867548, 19.700146947232497), (-19.977495263239916, 19.888676229181783), (-20.039201738647762, 19.699174045618065), (-19.748561911257866, 20.163580298891475), (-20.03920168904915, 19.699884258630846), (-19.7485619304407, 20.16286627661043), (-20.039388587400254, 19.8891738186569), (-19.954194226651907, 19.88936317279922), (-19.977495328447503, 19.888676266366474), (-20.03833730857332, 19.70141424581834), (-19.97749531351883, 19.88867621354325), (-19.97749528171539, 19.88867620852602), (-20.0381585641519, 19.701414190320975), (-20.025158970322536, 19.701414251251663), (-20.03920175471808, 19.703486208153663), (-20.03872077640699, 19.701414281718826), (-19.977495294813934, 19.888676253945505), (-20.039201707360007, 19.704011459014055)]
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


                    # with 0 AWGN, 5.0 aperture, TOP 20 6 dp and %4f %4f (20 items)
                    'resample_params_2' :  [(-19.969989271542772, 20.027105423074772), (-20.05163648224425, 19.96429876987895), (-19.664727899049012, 20.218317209813222), (-20.049898436163403, 19.96429877052151), (-19.96998921082036, 20.027364690923378), (-20.05227011775537, 19.963645228844598), (-20.052270194292987, 19.96269540543608), (-19.97031122100543, 20.027105416884524), (-20.05013700295126, 19.96429872760632), (-19.664789150494016, 20.21857977340983), (-19.970074232945535, 20.02710535019446), (-20.053258225575746, 19.85297388028289), (-20.052270161394745, 19.964298705305737), (-19.938928111743962, 20.027711608790923), (-19.938928090959962, 20.0286622207218), (-19.66484334521033, 20.216411971391835), (-20.05349696007147, 19.85357389572937), (-20.052270194107905, 19.962950020986227), (-20.05376928699593, 19.85202522419172), (-20.052270113746317, 19.96424747838182)]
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

                    # with 0 AWGN, 5.0 aperture, TOP 20 6 dp and %4f %4f (20 items)
                    'resample_params_2' :  [(-20.077826935428675, 20.322350511942204), (-20.081714633598494, 20.330618824673365), (-20.078401507988247, 20.33268196660265), (-19.955454830806275, 20.328307764722467), (-20.07840149369804, 20.334112854652403), (-20.074810515224726, 20.324813256482912), (-19.908384223889243, 20.329717858315007), (-20.075218202169026, 20.3224678242359), (-19.95498966869991, 20.329717848171413), (-20.075935542430443, 20.32429727334147), (-20.082121772828486, 20.329717875787765), (-20.078401505070588, 20.33216620444864), (-20.075169178402575, 20.325728070022024), (-20.080589478477123, 20.331134633484453), (-19.954989713217856, 20.329717811031514), (-20.073685521942707, 20.3253292240654), (-20.074093256705282, 20.322983802427643), (-20.080996665541306, 20.329717866265582), (-20.07823448326144, 20.337490479287453), (-20.07670188124871, 20.322866523727498)]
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

                    'dcs_type'              : ocn.DCS_GENERAL,
                    #'dcs_type'              : ocn.DCS_FREQUENCY_SPECIFIC,
                    #'dcs_by_frequency'      : {'160':0.159, '200':0.601, '320':0.27, '640':0.27, '800':0.922, '960':0.291, '1000':0.622, '1010':0.616, '1040':0.78, '1080':0.707, '1120':0.51, '1160':0.12, '2000':0.76, '2640':0.866, '2720':0.97 },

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

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE, -19.938836896943712, 19.70615847821614, 273600], # available, low freq relative center, hi freq relative center

                    # with 0 AWGN, 5.0 aperture, TOP 20 6 dp and %4f %4f (20 items)
                    'resample_params_2' : [(-19.939986034228014, 19.705380339181374), (-19.939986060489673, 19.70369313676383), (-19.87784633345359, 19.70558711657509), (-19.939986076235073, 19.706080647425097), (-19.87784634216814, 19.706780927514046), (-19.330756787563132, 20.436851252949964), (-19.940874992765657, 19.703151454418503), (-19.331203933372308, 20.438075760170477), (-19.939985998487828, 19.704886841921507), (-19.942845094531776, 19.70315143777907), (-19.3298626087078, 20.434402547306718), (-19.939986003897502, 19.703151427558623), (-19.330900577603416, 20.432492614011835), (-19.939986082029463, 19.703151423101644), (-19.941347726474305, 19.70315144451888), (-19.940243923670778, 19.70776824040763), (-19.941268640866156, 19.705873897771426), (-19.94237228838756, 19.703151453123382), (-19.9399860840972, 19.70418653911497), (-19.330309679343372, 20.43562684866629)]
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

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -17.697737251271974, 18.358173099415353, 205200], # available, low freq relative center, hi freq relative center

                    # with 0 AWGN, 5.0 aperture, TOP 20 6 dp and %4f %4f (20 items)
                    'resample_params_2' :  [(-17.699941738558437, 18.358306951284703), (-17.699519518413354, 18.363825259346413), (-17.702887773629982, 18.36036912834129), (-17.70330951678193, 18.35485132210647), (-17.69765013287997, 18.36454079629084), (-17.698051411652614, 18.35927680219629), (-17.698051389478223, 18.362732357966706), (-17.698051379804156, 18.364540741325527), (-17.6985101500361, 18.360792784655132), (-17.69805131550902, 18.363278763387825), (-17.703814425656446, 18.356367093500467), (-17.698051317491036, 18.364540786970792), (-17.701456072411474, 18.362855367285647), (-17.702382873627357, 18.358853003403738), (-17.703392730229325, 18.361885423228387), (-17.698051407790445, 18.361762597301322), (-17.697731352672236, 18.367810458987606), (-17.70187803021213, 18.357337048387308), (-17.700446459934255, 18.359822920024044), (-17.698051403984437, 18.364540780631387)]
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

                    #'include_params'       : 'FEC_VITERBI_3_PARAM_GROUP',
                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',

                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,    -20.05439999999976, 20.647242410602985, 182400], # available, low freq relative center, hi freq relative center

                    # with 0 AWGN and 5.0 aperture and 5 dp and %2f %2f (46 items)
                    #'resample_params_2'    :  [(-20.067453266915663, 20.638598339999135), (-20.067446535068484, 20.717152399388397), (-20.069553023980234, 20.719841843234462), (-19.914624277828352, 20.649246260224345), (-19.92602232058539, 20.639816309605067), (-20.07190118155313, 20.713515630675374), (-19.920651785291284, 20.648626174626088), (-20.06744649551706, 20.720026892869328), (-19.925901256315683, 20.646387322311057), (-19.92302592384158, 20.651586928467395), (-19.920529164176514, 20.650758425943877), (-20.075586503615114, 20.714926765875816), (-20.064893579220552, 20.647215023948092), (-19.922993882259334, 20.645559774954336), (-19.923010575279477, 20.64920778197984), (-20.066426777625793, 20.644342606981354), (-20.07486882760304, 20.713525116553228), (-19.922896905028665, 20.647604103037565), (-19.92299380672148, 20.643710195648055), (-20.06811856258264, 20.71613244389505), (-19.92377698506266, 20.64083861038762), (-20.067446448389546, 20.713513447271225), (-20.07046660889023, 20.712970053445815), (-19.922993845441397, 20.64186084952894), (-19.92660952532924, 20.648237359454697), (-20.067446538800596, 20.714278095003465), (-19.923655567446758, 20.647409587490756), (-19.922993828070048, 20.646581969815543), (-19.922993840405752, 20.6447323818345), (-20.0688357480592, 20.717987026624087), (-19.924363673502967, 20.649200628550943), (-20.065709974834135, 20.642492820478992), (-20.067447878150688, 20.71900699050161), (-20.063460210201356, 20.643515200291404), (-20.067456454299418, 20.64147037900466), (-20.065809518693186, 20.7191921258634), (-20.074151242088192, 20.71351815469916), (-20.07640143832282, 20.71352291777498), (-19.925314245824666, 20.72123160636079), (-20.068020082906514, 20.639425311049308), (-20.06744648269023, 20.715298042106042), (-20.064176849521573, 20.645364995476484), (-20.068934088619244, 20.71351340205092), (-19.91757644584777, 20.649930077845738), (-20.06427664038938, 20.638793947174918), (-20.064993262427834, 20.640643267224732)]


                    # with 0 AWGN and 5.0 aperture and 6 dp and %2 %6f (138 items)
                    #'resample_params_2' : [(-20.15684379756044, 20.675144740223914), (-20.161062552667318, 20.67208069600474), (-19.916087164176815, 20.655200425943576), (-20.153435601548153, 20.642494820478987), (-20.156832077244644, 20.670420052462987), (-20.100476232827305, 20.653156292481526), (-20.1568321216364, 20.6722716363613), (-20.160423302226036, 20.663653458758972), (-20.15190536211844, 20.64536699547648), (-20.15683214598039, 20.667547379621965), (-20.161952809170998, 20.660781110824928), (-19.90993641266391, 20.657437605017776), (-19.909919805058507, 20.660396398146986), (-20.1568429973604, 20.675144740223914), (-20.15953262645644, 20.674954148046936), (-19.909936332660436, 20.659415409581698), (-20.15118319168937, 20.6435172002914), (-20.099757301035197, 20.6513059960414), (-20.15424342444021, 20.67718712841247), (-20.162592378217823, 20.669207433018983), (-20.1466787794634, 20.64556177495433), (-19.913134445848073, 20.654372077845437), (-20.156495778391673, 20.676165965110386), (-20.145235366733914, 20.641862849528934), (-19.91005870175468, 20.659395862123347), (-20.165651727377963, 20.663461474141968), (-20.150375022003573, 20.648239359454692), (-19.90992598328876, 20.661418151764337), (-20.16412210311819, 20.666334359071016), (-20.15736398647573, 20.669398721508514), (-20.162675815981174, 20.66263196017917), (-20.1568321229272, 20.67329291428632), (-20.151269145272863, 20.6763563785712), (-19.90993642005833, 20.656415824243595), (-19.911473257625858, 20.6593745829025), (-20.14659208748276, 20.65213413328297), (-20.152713358396795, 20.640645267224727), (-20.155773389828937, 20.674314130625817), (-19.911596624387585, 20.657244312862304), (-20.159616556172068, 20.66837732896238), (-20.15683879631024, 20.675144740223914), (-19.914549296514906, 20.65807295592367), (-20.156832123960612, 20.66856870200877), (-19.90991213896018, 20.66326944215416), (-20.152627623623857, 20.647217023948087), (-19.916209785291585, 20.648628174626083), (-19.910889406526167, 20.655393981854786), (-20.14893091766544, 20.644539518448028), (-19.91525685567035, 20.65933430314658), (-19.90992972470076, 20.659384654129326), (-19.90993639829867, 20.65826616388199), (-19.910765935094787, 20.659360496905947), (-19.91005870175468, 20.659395061923533), (-19.910765935094787, 20.659365398131285), (-19.909924883013673, 20.661418151764337), (-20.156868666278342, 20.640449875863396), (-20.15046111231959, 20.641667638348963), (-19.91005870175468, 20.6594154670247), (-20.1459570276013, 20.64371219564805), (-20.148209002058366, 20.642689947821736), (-20.166457916564696, 20.659415409923213), (-20.16573467331773, 20.65941537375602), (-20.14748717747011, 20.640840610387613), (-20.09985143025733, 20.644734381834496), (-20.158086775315724, 20.67125029684553), (-20.156832321686352, 20.6722716363613), (-20.15684907125251, 20.678018033115677), (-19.913964800928625, 20.649650184586335), (-19.91005870175468, 20.65940536449898), (-19.91525685567035, 20.65932420062086), (-20.156852062436656, 20.676996799688823), (-19.90990928824749, 20.66326944215416), (-20.156839896585097, 20.675144740223914), (-20.152799065912177, 20.673483675829175), (-20.15685946428698, 20.676996799688823), (-20.159700459204487, 20.661802600812507), (-20.156856763611813, 20.676996799688823), (-19.909911138710186, 20.66326944215416), (-20.156846070502297, 20.678018033115677), (-20.156860464227975, 20.640449875863396), (-20.156855963411772, 20.676996799688823), (-19.909929924750713, 20.65938485417928), (-19.909936328095, 20.65928795328273), (-19.909913139210175, 20.66326944215416), (-19.90991650423325, 20.660396398146986), (-20.156846060602902, 20.674123453748052), (-19.909931864765895, 20.659567094816566), (-19.91005870175468, 20.65941516694943), (-19.913841826579528, 20.656222400218212), (-20.156847970977424, 20.678018033115677), (-19.909927624175452, 20.659379452828944), (-19.91525685567035, 20.65932800157111), (-20.164928465571165, 20.661610399998835), (-20.15352119964905, 20.675335285385472), (-20.156840496735185, 20.675144740223914), (-19.913011327667846, 20.65934478018039), (-19.91525685567035, 20.659335303396574), (-20.156865565503267, 20.640449875863396), (-19.909915804058073, 20.660396398146986), (-20.15684386005273, 20.674123453748052), (-20.163398913957963, 20.664483042912934), (-19.91525685567035, 20.65933140242123), (-20.156832142296025, 20.67144132183057), (-19.91005870175468, 20.659402163698815), (-20.156860364202885, 20.640449875863396), (-19.90993216484071, 20.659567094816566), (-20.156856263486816, 20.676996799688823), (-19.913011327667846, 20.659344880205254), (-19.909936065816055, 20.659567094816566), (-19.913011327667846, 20.659352782180804), (-19.90991428949792, 20.66326944215416), (-19.91525685567035, 20.659320999820693), (-20.10057025368792, 20.646583969815538), (-20.156850461703016, 20.674123453748052), (-20.15683599560998, 20.675144740223914), (-20.156834522236295, 20.6722716363613), (-20.15684736092794, 20.674123453748052), (-20.156847370827563, 20.678018033115677), (-19.913011327667846, 20.65935458263084), (-20.156848171027605, 20.678018033115677), (-19.909916004108254, 20.660396398146986), (-19.910765935094787, 20.65936349765593), (-19.91525685567035, 20.65932580102094), (-20.15685207200272, 20.678018033115677), (-20.156837395959883, 20.675144740223914), (-19.90993032485062, 20.659390855679476), (-19.909927124050455, 20.659376152003688), (-19.91525685567035, 20.659316598720352), (-19.91005870175468, 20.659409965649274), (-19.909924182838722, 20.661418151764337), (-20.156843969977217, 20.678018033115677), (-20.156851671902814, 20.678018033115677), (-19.909918804808285, 20.660396398146986), (-19.913011327667846, 20.659342079504995), (-20.156864665278135, 20.640449875863396), (-19.909934065315838, 20.659567094816566), (-19.909922082313642, 20.661418151764337), (-19.91525685567035, 20.65931789904539)]

                    # with 3 AWGN, Top 20, 5.0 aperture, 6 dp and %4f %6f (20 items)
                    #'resample_params_2' :  [(-20.16412210311819, 20.666334359071016), (-20.156832077244644, 20.670420052462987), (-20.161869261715538, 20.667355874818213), (-20.16114623639055, 20.66550455007973), (-20.155051092344365, 20.672462529617405), (-19.916087164176815, 20.655200425943576), (-20.14748717747011, 20.640840610387613), (-19.911596624387585, 20.657244312862304), (-20.1568321229272, 20.67329291428632), (-20.156832123960612, 20.66856870200877), (-20.166457916564696, 20.659415409923213), (-20.158809655303685, 20.673102105676662), (-20.14893091766544, 20.644539518448028), (-20.147400622338182, 20.64741158749075), (-20.148122556242242, 20.649261633302103), (-20.164928465571165, 20.661610399998835), (-20.15736398647573, 20.669398721508514), (-20.16420529495349, 20.659759559242048), (-20.100476232827305, 20.653156292481526), (-19.911473257625858, 20.6593745829025)]

                    # with 0 AWGN, Top 20, 5.0 aperture, 6 dp and %4f %6f (20 items)
                    #'resample_params_2' :  [(-19.912303931428823, 20.659094877197504), (-20.16033950883434, 20.67022889573309), (-20.15683214598039, 20.667547379621965), (-20.145870226328043, 20.65028384549555), (-19.911596624387585, 20.657244312862304), (-20.148209002058366, 20.642689947821736), (-20.160423302226036, 20.663653458758972), (-20.165651727377963, 20.663461474141968), (-20.15727970111402, 20.675975504667576), (-20.15118319168937, 20.6435172002914), (-19.909936332660436, 20.659415409581698), (-20.145148456196694, 20.64843379102149), (-19.90993641266391, 20.657437605017776), (-19.91005870175468, 20.6594154670247), (-20.09985143025733, 20.644734381834496), (-20.164928465571165, 20.661610399998835), (-20.153435601548153, 20.642494820478987), (-19.90993642005833, 20.656415824243595), (-20.158170924293245, 20.664674895744838), (-19.913134445848073, 20.654372077845437)]

                    # with 0 AWGN, Top 20, 5.0 aperture, 6 dp and %2f %2f (20 items)
                    #'resample_params_2' :  [(-20.156832142296025, 20.67144132183057), (-20.162592378217823, 20.669207433018983), (-20.166457916564696, 20.659415409923213), (-20.09985143025733, 20.644734381834496), (-20.161062552667318, 20.67208069600474), (-20.1663750803923, 20.665312781714874), (-20.15046111231959, 20.641667638348963), (-20.15424342444021, 20.67718712841247), (-19.912303931428823, 20.659094877197504), (-20.1568321229272, 20.67329291428632), (-20.161952809170998, 20.660781110824928), (-20.156495778391673, 20.676165965110386), (-20.164928465571165, 20.661610399998835), (-20.1459570276013, 20.64371219564805), (-20.155051092344365, 20.672462529617405), (-20.145870226328043, 20.65028384549555), (-20.14893091766544, 20.644539518448028), (-20.15118319168937, 20.6435172002914), (-20.16412210311819, 20.666334359071016), (-20.15352119964905, 20.675335285385472)]

                    # with 0 AWGN, Top 20, 3.0 aperture, 6 dp and %4f %4f (3 items)
                    #'resample_params_2' : [(-20.099757301035197, 20.6513059960414), (-20.10057025368792, 20.646583969815538), (-20.100476232827305, 20.653156292481526)]

                    # with 0 AWGN, Top 20, 4.0 aperture, 6 dp and %4f %4f (20 items)
                    #'resample_params_2' :  [(-20.099757301035197, 20.6513059960414), (-20.145870226328043, 20.65028384549555), (-20.15118319168937, 20.6435172002914), (-20.152713358396795, 20.640645267224727), (-20.14965292430793, 20.64638932231105), (-20.147400622338182, 20.64741158749075), (-20.1459570276013, 20.64371219564805), (-20.148122556242242, 20.649261633302103), (-20.14893091766544, 20.644539518448028), (-20.155688147254068, 20.641472379004654), (-20.15046111231959, 20.641667638348963), (-20.10057025368792, 20.646583969815538), (-20.100476232827305, 20.653156292481526), (-20.1466787794634, 20.64556177495433), (-20.15190536211844, 20.64536699547648), (-20.153435601548153, 20.642494820478987), (-20.145148456196694, 20.64843379102149), (-20.148209002058366, 20.642689947821736), (-20.09985143025733, 20.644734381834496), (-20.154157935782223, 20.64434460698135)]

                    # with 0 AWGN, 4.0 aperture, 6 dp and %4f %4f (15 items)
                    'resample_params_2' : [(-20.1466787794634, 20.64556177495433), (-20.14965292430793, 20.64638932231105), (-20.147400622338182, 20.64741158749075), (-20.148122556242242, 20.649261633302103), (-20.150375022003573, 20.648239359454692), (-20.099757301035197, 20.6513059960414), (-20.156860364202885, 20.640449875863396), (-20.152713358396795, 20.640645267224727), (-20.09985143025733, 20.644734381834496), (-20.100476232827305, 20.653156292481526), (-20.1459570276013, 20.64371219564805), (-20.155688147254068, 20.641472379004654), (-20.10057025368792, 20.646583969815538), (-20.148209002058366, 20.642689947821736), (-20.14748717747011, 20.640840610387613)]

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

                    #'sample_rate'           : 48000,
                    #'symbol_block_size'     : 1200 * 6,

                    'include_params'       : 'FEC_VITERBI_PARAM_GROUP',
                    'crc_params'           : (ocn.CRC_VFEC, ocn.EXTRAPOLATE_NONE, 8, 21),      # enable, encode crc_segment_size, decode crc_segment_size  

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -18.671066666666547, 20.867620005001072, 120000], # available, low freq relative center, hi freq relative center

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.881999606798672, 19.420887356321828, 136800], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.88001407895854, 19.410804678362638, 136800], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.87864093567282, 19.415834335776935, 136800], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.879487147225518, 19.41377081989799, 136800], # available, low freq relative center, hi freq relative center

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,   -19.878936009441077, 19.41509565110573, 136800], # available, low freq relative center, hi freq relative center

                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.88001407895854, 19.410804678362638, 136800], # available, low freq relative center, hi freq relative center

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.886847149623236, 19.40450524469361, 136800], # available, low freq relative center, hi freq relative center



                    #'resample_params_2'    : [ (-19.880524806640324, 19.410804678362638), (-19.87864093567282, 19.416104803393637), (-19.88314396142914, 19.415905553581297 ) ],
                    #'resample_params_2'    : [ (-19.878819980433946,  20.11255906432757), (-19.761681871345218, 19.410804678362638), (-18.65937076023374, 20.88134372014042), (-19.761681871345218, 20.11255906432757), (-20.229518128655172, 19.410804678362638), (-18.659064683714632, 20.87434797120318), (-19.88199057308202, 20.11255906432757) ],


                    # with 0 AWGN and 2.0 aperture (18 items)
                    #'resample_params_2'    : [(-19.881563074628957, 19.408610722568255), (-19.880013673501026, 19.412617021976757), (-19.885026164384954, 19.408379650410325), (-19.882033429706553, 19.409792221178577), (-19.88613679905575, 19.406484723259155), (-19.887548495221836, 19.40646966222721), (-19.880013178733407, 19.411204678362537), (-19.88408520436701, 19.406484893283732), (-19.886607324886654, 19.406485605113176), (-19.883614783681423, 19.40648590074784), (-19.8800200580597, 19.417574450587153), (-19.880017689452416, 19.414980364635767), (-19.881092759089597, 19.40742932327521), (-19.880013661216253, 19.413798643638074), (-19.880017312126256, 19.412386288166317), (-19.88001413448069, 19.416392618394184), (-19.887077890273986, 19.40647458326407), (-19.88001308587036, 19.410023167886038)]

                    # with 0 AWGN and 3.0 aperture and 4 dp and %4f (28 items)
                    #'resample_params_2'    : [(-19.880014434555733, 19.415992618394284), (-19.880019757984655, 19.417174450587254), (-19.88509670372696, 19.40916123648185), (-19.880019589927542, 19.414580364635867), (-19.88001407895854, 19.410804678362638), (-19.882103824327714, 19.410573819119236), (-19.885266312775457, 19.406484640866665), (-19.882744402538037, 19.40648470693236), (-19.886677890274086, 19.40647368303894), (-19.88573679905585, 19.406484723259155), (-19.880019412651336, 19.411986288166418), (-19.8800254581397, 19.415762184983123), (-19.880025521030575, 19.41835638213888), (-19.88368520436711, 19.40648459320869), (-19.886207324886755, 19.406484704888044), (-19.88001413280722, 19.40844175672396), (-19.88022248308357, 19.40648458242731), (-19.880013673501026, 19.412217021976858), (-19.887148495221936, 19.406469962302253), (-19.881633429706653, 19.409392221178678), (-19.880014186145445, 19.40962316788614), (-19.883214783681524, 19.4064846004228), (-19.88002518597864, 19.413167997309756), (-19.880014361391204, 19.413398643638175), (-19.881163074629058, 19.408210722568356), (-19.880014025376568, 19.41103549963941), (-19.880692759089698, 19.40702932327531), (-19.88001411668847, 19.40985407661333)]

                    # with 0 AWGN and 3.0 aperture and 4 dp and %3f (26 items)
                    #'resample_params_2'    :  [(-19.885266312775457, 19.406484640866665), (-19.88257425849747, 19.411755516401854), (-19.880014434555733, 19.415992618394284), (-19.8800254581397, 19.415762184983123), (-19.88573679905585, 19.406484723259155), (-19.886207324886755, 19.406484704888044), (-19.88002518597864, 19.413167997309756), (-19.883214783681524, 19.4064846004228), (-19.88001411668847, 19.40985407661333), (-19.884626164385054, 19.407979650410425), (-19.88368520436711, 19.40648459320869), (-19.887148495221936, 19.406469962302253), (-19.880025521030575, 19.41835638213888), (-19.88001413280722, 19.40844175672396), (-19.880014361391204, 19.413398643638175), (-19.882744402538037, 19.40648470693236), (-19.880019589927542, 19.414580364635867), (-19.880019412651336, 19.411986288166418), (-19.886677890274086, 19.40647368303894), (-19.88001407895854, 19.410804678362638), (-19.880013673501026, 19.412217021976858), (-19.880014025376568, 19.41103549963941), (-19.881163074629058, 19.408210722568356), (-19.880692759089698, 19.40702932327531), (-19.880014186145445, 19.40962316788614), (-19.88022248308357, 19.40648458242731)]


                    # with 0 AWGN and 2.0 aperture and 4 dp and %2f (9 items)
                    #'resample_params_2'    :  [(-19.881163074629058, 19.408210722568356), (-19.884626164385054, 19.407979650410425), (-19.880019412651336, 19.411986288166418), (-19.887148495221936, 19.406469962302253), (-19.881633429706653, 19.409392221178678), (-19.88368520436711, 19.40648459320869), (-19.880014434555733, 19.415992618394284), (-19.880692759089698, 19.40702932327531), (-19.880019757984655, 19.417174450587254)]

                    # with 0 AWGN and 3.0 aperture and 4 dp and %2f (13 items)
                    #'resample_params_2'    :  [(-19.880014434555733, 19.415992618394284), (-19.883214783681524, 19.4064846004228), (-19.88257425849747, 19.411755516401854), (-19.880692759089698, 19.40702932327531), (-19.880019757984655, 19.417174450587254), (-19.886677890274086, 19.40647368303894), (-19.880013673501026, 19.412217021976858), (-19.881633429706653, 19.409392221178678), (-19.88022248308357, 19.40648458242731), (-19.88368520436711, 19.40648459320869), (-19.880025521030575, 19.41835638213888), (-19.8800254581397, 19.415762184983123), (-19.88001413280722, 19.40844175672396)]

                    # with 0 AWGN and 4.0 aperture and 4 dp and %2f (15 items)
                    #'resample_params_2'    : [(-19.880692759089698, 19.40702932327531), (-19.88001411668847, 19.40985407661333), (-19.880019589927542, 19.414580364635867), (-19.880013673501026, 19.412217021976858), (-19.88022248308357, 19.40648458242731), (-19.88002518597864, 19.413167997309756), (-19.88001413280722, 19.40844175672396), (-19.880025521030575, 19.41835638213888), (-19.755761118011833, 19.42472705825162), (-19.880014434555733, 19.415992618394284), (-19.884155664599803, 19.40679816367242), (-19.8800254581397, 19.415762184983123), (-19.880019757984655, 19.417174450587254), (-19.88368520436711, 19.40648459320869), (-19.880031323598587, 19.4195384130619)]

                    # with 0 AWGN and 4.0 aperture and 4 dp and %2f (20 items) top 5 only X 4
                    #'resample_params_2'    : [(-19.880014361391204, 19.413398643638175), (-19.88761913973576, 19.40656696604492), (-19.880019412651336, 19.411986288166418), (-19.882744402538037, 19.40648470693236), (-19.884155664599803, 19.40679816367242), (-19.880014361391204, 19.413398643638175), (-19.88761913973576, 19.40656696604492), (-19.880019412651336, 19.411986288166418), (-19.882744402538037, 19.40648470693236), (-19.884155664599803, 19.40679816367242), (-19.880014361391204, 19.413398643638175), (-19.88761913973576, 19.40656696604492), (-19.880019412651336, 19.411986288166418), (-19.882744402538037, 19.40648470693236), (-19.884155664599803, 19.40679816367242), (-19.880014361391204, 19.413398643638175), (-19.88761913973576, 19.40656696604492), (-19.880019412651336, 19.411986288166418), (-19.882744402538037, 19.40648470693236), (-19.884155664599803, 19.40679816367242)]

                    # with 0 AWGN and 4.0 aperture and 4 dp and %2f (2 items) top 2 only X 1
                    #'resample_params_2'    : [(-19.887317661934958, 19.405686012647948), (-19.88257425849747, 19.411755516401854)]

                    # with 0 AWGN and 5.0 aperture and 4 dp and %2f (1 items) top 1 only X 1
                    #'resample_params_2'    : [(-19.886847149623236, 19.40450524469361)]

                    # with 0 AWGN and 5.0 aperture and 4 dp and %2f (10 items) top 1 only X 10
                    #'resample_params_2'    : [(-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361)]

                    # with 0 AWGN and 4.0 aperture and 4 dp and %2f (5 items) top 5 only X 1
                    #'resample_params_2'    : [(-19.880014361391204, 19.413398643638175), (-19.88761913973576, 19.40656696604492), (-19.880019412651336, 19.411986288166418), (-19.882744402538037, 19.40648470693236), (-19.884155664599803, 19.40679816367242)]

                    # with 0 AWGN and 4.0 aperture and 4 dp and %2f (10 items) top 2 only X 5
                    #'resample_params_2'    : [(-19.887317661934958, 19.405686012647948), (-19.88257425849747, 19.411755516401854), (-19.887317661934958, 19.405686012647948), (-19.88257425849747, 19.411755516401854), (-19.887317661934958, 19.405686012647948), (-19.88257425849747, 19.411755516401854), (-19.887317661934958, 19.405686012647948), (-19.88257425849747, 19.411755516401854), (-19.887317661934958, 19.405686012647948), (-19.88257425849747, 19.411755516401854)]

                    # with 0 AWGN and 5.0 aperture and 4 dp and %2f (24 items)
                    #'resample_params_2'    :  [(-19.881633429706653, 19.409392221178678), (-19.88573679905585, 19.406484723259155), (-19.887148495221936, 19.406469962302253), (-19.88001413280722, 19.40844175672396), (-19.882744402538037, 19.40648470693236), (-19.880019757984655, 19.417174450587254), (-19.75573676344061, 19.41858660263142), (-19.755736700612943, 19.417404758598195), (-19.880031165832406, 19.416944104691993), (-19.880014032647523, 19.406484670914097), (-19.88003606541838, 19.42072054336836), (-19.880025521030575, 19.41835638213888), (-19.88002518597864, 19.413167997309756), (-19.880031323598587, 19.4195384130619), (-19.880692759089698, 19.40702932327531), (-19.88368520436711, 19.40648459320869), (-19.75575261027211, 19.420950588777032), (-19.755744467258864, 19.41976854602035), (-19.755736676870356, 19.41622301390794), (-19.755736675850585, 19.411266282958195), (-19.756172054069793, 19.414810885547467), (-19.755761192485124, 19.422132730914882), (-19.8800254581397, 19.415762184983123), (-19.75573661634121, 19.41362925203407)]

                    # with 0 AWGN and 3.0 aperture and 2 dp and %2f (12 items)
                    #'resample_params_2'    :  [(-19.880013032532133, 19.40884175672386), (-19.880013673501026, 19.412617021976757), (-19.88408520436701, 19.406484893283732), (-19.8800200580597, 19.417574450587153), (-19.887548495221836, 19.40646966222721), (-19.880017312126256, 19.412386288166317), (-19.883614783681423, 19.40648590074784), (-19.880013178733407, 19.411204678362537), (-19.88801913973566, 19.40696696604482), (-19.880024020655583, 19.41875638213878), (-19.88062248308347, 19.406484082302313), (-19.880023757714525, 19.416162184983023)]

                    # with 0 AWGN and 3.0 aperture and 2 dp (28 items)
                    #'resample_params_2'    : [(-19.886607324886654, 19.406485605113176), (-19.880013032532133, 19.40884175672386), (-19.887548495221836, 19.40646966222721), (-19.880023485553465, 19.413567997309656), (-19.88001308587036, 19.410023167886038), (-19.885666312775356, 19.406485941191704), (-19.883144402537937, 19.406485007007404), (-19.88613679905575, 19.406484723259155), (-19.880013816613427, 19.410254076613228), (-19.887077890273986, 19.40647458326407), (-19.882503824327614, 19.410973819119135), (-19.881563074628957, 19.408610722568255), (-19.885496703726858, 19.40956123648175), (-19.882033429706553, 19.409792221178577), (-19.880017312126256, 19.412386288166317), (-19.88062248308347, 19.406484082302313), (-19.880013661216253, 19.413798643638074), (-19.881092759089597, 19.40742932327521), (-19.880024020655583, 19.41875638213878), (-19.880013673501026, 19.412617021976757), (-19.88001413448069, 19.416392618394184), (-19.880013178733407, 19.411204678362537), (-19.8800200580597, 19.417574450587153), (-19.883614783681423, 19.40648590074784), (-19.880017689452416, 19.414980364635767), (-19.88408520436701, 19.406484893283732), (-19.880023757714525, 19.416162184983023), (-19.880013725301524, 19.41143549963931)]

                    # with 0 AWGN and 4.0 aperture and 4 dp and %2f (5 items) top 5 only X 1
                    #'resample_params_2'    : [(-19.880014361391204, 19.413398643638175), (-19.88761913973576, 19.40656696604492), (-19.880019412651336, 19.411986288166418), (-19.882744402538037, 19.40648470693236), (-19.884155664599803, 19.40679816367242)]

                    # with 0 AWGN and 4.0 aperture and 4 dp and %2f (10 items) top 2 only X 5 ?????????????????
                    #'resample_params_2'    : [(-19.887317661934958, 19.405686012647948), (-19.88257425849747, 19.411755516401854), (-19.887317661934958, 19.405686012647948), (-19.88257425849747, 19.411755516401854), (-19.887317661934958, 19.405686012647948), (-19.88257425849747, 19.411755516401854), (-19.887317661934958, 19.405686012647948), (-19.88257425849747, 19.411755516401854), (-19.887317661934958, 19.405686012647948), (-19.88257425849747, 19.411755516401854)]


                    # with 0 AWGN and 5.0 aperture and 4 dp and %2f (5 items) top 1 only X 5
                    #'resample_params_2'    : [(-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361), (-19.886847149623236, 19.40450524469361)]


                    # with 0 AWGN and 4.0 aperture and 4 dp and %2f 1 test item
                    #'resample_params_2'    : [(-17.11081944429202, 22.25151656120579)]

                    # with 0 AWGN and 4.0 aperture and 4 dp and %2f (15 items)
                    #'resample_params_2'    : [(-19.880692759089698, 19.40702932327531), (-19.88001411668847, 19.40985407661333), (-19.880019589927542, 19.414580364635867), (-19.880013673501026, 19.412217021976858), (-19.88022248308357, 19.40648458242731), (-19.88002518597864, 19.413167997309756), (-19.88001413280722, 19.40844175672396), (-19.880025521030575, 19.41835638213888), (-19.755761118011833, 19.42472705825162), (-19.880014434555733, 19.415992618394284), (-19.884155664599803, 19.40679816367242), (-19.8800254581397, 19.415762184983123), (-19.880019757984655, 19.417174450587254), (-19.88368520436711, 19.40648459320869), (-19.880031323598587, 19.4195384130619)]


                    # with 0 AWGN and 5.0 aperture and 6 dp and %6f (64 items)
                    'resample_params_2' : [(-19.880014497898628, 19.410619756723918), (-19.883981758857317, 19.406485067750282), (-19.880034016545096, 19.41912210469195), (-19.886804164385012, 19.410157650410383), (-19.756757776086033, 19.42194654602031), (-19.88193024660609, 19.406844822592348), (-19.882870759089656, 19.409207323275268), (-19.75695503594079, 19.413444282958153), (-19.880014467836418, 19.409669528446557), (-19.880014494772013, 19.408257232292954),
                                           (-19.88003081574493, 19.41912210469195), (-19.88979713973572, 19.40874496604488), (-19.887745282630704, 19.412520921898704), (-19.880031572543658, 19.42053438213884), (-19.880818935672778, 19.412982678362596), (-19.887914799055807, 19.40648507334663), (-19.75788500893941, 19.41580725203403), (-19.884922402537995, 19.406485057019836), (-19.881759475051012, 19.415345997309714), (-19.889025149623194, 19.40232724469365),
                                           (-19.757687929669373, 19.42431073091484), (-19.886973866041444, 19.40610160648407), (-19.880031215844838, 19.41912210469195), (-19.880014466775947, 19.412032076613286), (-19.886033091190257, 19.40373994751849), (-19.755827778882576, 19.419582758598153), (-19.888855890274044, 19.406474478237897), (-19.888855890274044, 19.406476318698196), (-19.880989892215894, 19.40648511412769), (-19.880022440640232, 19.416758364635825),
                                           (-19.888855890274044, 19.40647335795802), (-19.880014423688635, 19.414395021976816), (-19.880025170943327, 19.42053438213884), (-19.880036515530946, 19.42289854336832), (-19.888855890274044, 19.40647832920058), (-19.88381142970661, 19.411570221178636), (-19.880037315730988, 19.42289854336832), (-19.888855890274044, 19.4064708673352), (-19.880036315480993, 19.42289854336832), (-19.88003087236848, 19.42053438213884),
                                           (-19.880039716331112, 19.42289854336832), (-19.880025541415307, 19.416758364635825), (-19.880019439890248, 19.416758364635825), (-19.880021240340284, 19.416758364635825), (-19.88001820049726, 19.418170618394242), (-19.880016490069693, 19.418170618394242), (-19.880019440807246, 19.418170618394242), (-19.888855890274044, 19.40647704888056), (-19.88001721024966, 19.418170618394242), (-19.88002767156854, 19.42053438213884),
                                           (-19.880029371993487, 19.42053438213884), (-19.880016810149755, 19.418170618394242), (-19.880019940015245, 19.416758364635825), (-19.880014359536972, 19.418170618394242), (-19.880028571793446, 19.42053438213884), (-19.880027971643585, 19.42053438213884), (-19.88003901615616, 19.42289854336832), (-19.88002284074014, 19.416758364635825), (-19.880025671068324, 19.42053438213884), (-19.880035816995132, 19.41912210469195),
                                           (-19.88002817169354, 19.42053438213884), (-19.8800152697645, 19.418170618394242), (-19.880017120227194, 19.418170618394242), (-19.88003431662014, 19.41912210469195)]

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

                    'persistent_search'     : (1, 0.95, -0.002, "yes"), #hi range, lo range, inc, scan entire range

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.98685614035071, 19.31919602532207, 91200], #1402
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -20.82016140350902, 18.118407017544087, 91200], #1401
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -19.82043047077582, 19.118407017544087, 91200], #1400
                    #'resample_params_2'    : [(-19.82016140350902, 19.118407017544087), ( -19.82016140350902,  20.17103859649137 ), (-19.644722807017843, 19.118407017544087 ), ( -17.98685614035071,  21.311389473684358), (-18.065775438596802,  21.312229283636725), (-17.020865790131666, 21.315538410918407 ), (-19.82054950053316, 19.293845614035263 ), (-19.644722807017843, 19.302645614034873 ), (-19.644722807017843, 17.62717894736852 ), (-19.82016140350902, 19.118407017544087 ), (-17.98150600281656, 21.31228449744026 ), (-19.82016140350902,  19.302645614034873 ), (-19.820944999407857, 19.302645614034873 ), (-17.985790073834323, 20.17103859649137 ), (-19.82082136850022, 17.62717894736852 ), (-19.826797462523473, 17.62717894736852 ), (-19.82016140350902, 17.62717894736852), (-19.644722807017843,  17.62717894736852), ( -19.644722807017843,  17.62717894736852), (-17.98685614035071,  19.82016140350879) ],

                    # with 0 AWGN and 4.0 aperture and 4 dp and %2f (16 items)
                    #'resample_params_2'    :  [(-19.823764896889543, 19.124115270017683), (-19.817514426092885, 19.13754249303588), (-19.816112175758008, 19.134032297258045), (-19.82825085158447, 19.121978849127572), (-19.8204305785996, 19.122743122947668), (-19.826846707860796, 19.118470654480234), (-19.825442918229328, 19.11496334451681), (-19.82043053974894, 19.119235697293334), (-19.820428770621447, 19.12625143320838), (-19.82236140350892, 19.12060701754399), (-19.81919461071584, 19.128387338746506), (-19.820430597113045, 19.113593166197234), (-19.820958264034743, 19.11709964971533), (-19.820431516110375, 19.13189659165687), (-19.816390577982247, 19.121371487297665), (-19.824039482555463, 19.11145691890283)]

                    # with 0 AWGN and 4.0 aperture and 4 dp and %3f (19 items)
                    #'resample_params_2'    :  [(-19.82236140350892, 19.12060701754399), (-19.82825085158447, 19.121978849127572), (-19.817514426092885, 19.13754249303588), (-19.82043411676068, 19.13189659165687), (-19.823764896889543, 19.124115270017683), (-19.82712029575714, 19.108393875099637), (-19.816390577982247, 19.121371487297665), (-19.82043053974894, 19.119235697293334), (-19.825442918229328, 19.11496334451681), (-19.820958264034743, 19.11709964971533), (-19.824039482555463, 19.11145691890283), (-19.816112175758008, 19.134032297258045), (-19.81779241758113, 19.124878970738337), (-19.8204305785996, 19.122743122947668), (-19.831604731522248, 19.10807822578863), (-19.820427970421406, 19.12625143320838), (-19.820430597113045, 19.113593166197234), (-19.826846707860796, 19.118470654480234), (-19.81919461071584, 19.128387338746506)]

                    # with 0 AWGN and 4.0 aperture and 4 dp and %1f (6 items)
                    #'resample_params_2'    :   [(-19.82712029575714, 19.108393875099637), (-19.82043053974894, 19.119235697293334), (-19.823764896889543, 19.124115270017683), (-19.817514426092885, 19.13754249303588), (-19.820958264034743, 19.11709964971533), (-19.82236140350892, 19.12060701754399)]




                    # with 0 AWGN and 4.0 aperture and 2 dp and %2f (16 items)
                    #'resample_params_2'    :   [(-19.82845085158442, 19.122178849127522), (-19.820430228512123, 19.122943122947618), (-19.821158264034693, 19.117299649715278), (-19.815912175758058, 19.134232297257995), (-19.831532553268516, 19.116534033710195), (-19.827046707860745, 19.118670654480184), (-19.817314426092935, 19.13774249303583), (-19.831804731522197, 19.10787822578868), (-19.824239482555413, 19.11165691890278), (-19.820429646875482, 19.113793166197183), (-19.81899461071589, 19.128587338746456), (-19.825642918229278, 19.11516334451676), (-19.820427720358794, 19.12645143320833), (-19.8203971575208, 19.13209659165682), (-19.816190577982297, 19.121571487297615), (-19.81759241758118, 19.125078970738286)]

                    # with 0 AWGN and 2.0 aperture and 2 dp and %2f (9 items)
                    #'resample_params_2'    :  [(-19.821158264034693, 19.117299649715278), (-19.820430228512123, 19.122943122947618), (-19.815912175758058, 19.134232297257995), (-19.81899461071589, 19.128587338746456), (-19.820427720358794, 19.12645143320833), (-19.827046707860745, 19.118670654480184), (-19.81759241758118, 19.125078970738286), (-19.825642918229278, 19.11516334451676), (-19.831532553268516, 19.116534033710195)]

                    # with 0 AWGN and 3.0 aperture and 2 dp and %2f (13 items)
                    #'resample_params_2'    :  [(-19.824239482555413, 19.11165691890278), (-19.825642918229278, 19.11516334451676), (-19.821158264034693, 19.117299649715278), (-19.823964896889493, 19.124315270017632), (-19.81759241758118, 19.125078970738286), (-19.82256140350887, 19.12080701754394), (-19.816190577982297, 19.121571487297615), (-19.81899461071589, 19.128587338746456), (-19.831804731522197, 19.10787822578868), (-19.8203971575208, 19.13209659165682), (-19.827046707860745, 19.118670654480184), (-19.815912175758058, 19.134232297257995), (-19.820427720358794, 19.12645143320833)]

                    # with 0 AWGN and 5.0 aperture and 2 dp and %2f (20 items)
                    #'resample_params_2'    :  [(-19.815912175758058, 19.134232297257995), (-19.816190577982297, 19.121571487297615), (-19.821158264034693, 19.117299649715278), (-19.820427720358794, 19.12645143320833), (-19.81899461071589, 19.128587338746456), (-19.817314426092935, 19.13774249303583), (-19.83012811333265, 19.11302678165157), (-19.8203971575208, 19.13209659165682), (-19.820882680339082, 19.12996062840989), (-19.831804731522197, 19.10787822578868), (-19.820449720544502, 19.135606729804294), (-19.820429646875482, 19.113793166197183), (-19.825642918229278, 19.11516334451676), (-19.81927201477606, 19.115929155910862), (-19.82283640070591, 19.10839343781845), (-19.82536874431071, 19.127824407471053), (-19.827046707860745, 19.118670654480184), (-19.831532553268516, 19.116534033710195), (-19.824239482555413, 19.11165691890278), (-19.81759241758118, 19.125078970738286)]

                    # with 0 AWGN and 5.0 aperture and 6 dp and %6f (39 items)
                    #'resample_params_2'    :  [(-19.830178703720094, 19.10459568395072), (-19.820430597113045, 19.11357116619729), (-19.822339403508977, 19.120585017544045), (-19.82043053974894, 19.11921369729339), (-19.831310553268622, 19.1163120337103), (-19.828228851584527, 19.121956849127628), (-19.817814417581076, 19.124856970738392), (-19.82682470786085, 19.11844865448029), (-19.8204289706714, 19.126229433208437), (-19.819216610715785, 19.128365338746562), (-19.819494014775955, 19.115707155910968), (-19.831582731522303, 19.108100225788576), (-19.82043206124672, 19.131874591656924), (-19.820428570571266, 19.126229433208437), (-19.8204305785996, 19.122721122947723), (-19.820428670596357, 19.126229433208437), (-19.8209362640348, 19.117077649715384), (-19.82043788270221, 19.131874591656924), (-19.825146744310814, 19.12760240747116), (-19.81641257798219, 19.12134948729772), (-19.825420918229383, 19.114941344516865), (-19.822614400706016, 19.108393887931015), (-19.816134175757952, 19.1340102972581), (-19.820457972607755, 19.1353847298044), (-19.81753642609283, 19.137520493035936), (-19.8204510708822, 19.1353847298044), (-19.828502027540253, 19.109298413980696), (-19.82043450185688, 19.131874591656924), (-19.82401748255552, 19.111434918902887), (-19.820431571124118, 19.131874591656924), (-19.82043047104662, 19.126229433208437), (-19.82045957300761, 19.1353847298044), (-19.827098295757196, 19.108393875099637), (-19.820450070631978, 19.1353847298044), (-19.82042817047136, 19.126229433208437), (-19.820427970421406, 19.126229433208437), (-19.820429270746217, 19.126229433208437), (-19.820434581876953, 19.131874591656924), (-19.820431081001743, 19.131874591656924)]


                    # with 0 AWGN, 5.0 aperture, TOP 20 6 dp and %4f %4f (20 items)
                    #'resample_params_2' :  [(-19.822339403508977, 19.120585017544045), (-19.8204305785996, 19.122721122947723), (-19.8237428968896, 19.124093270017738), (-19.819216610715785, 19.128365338746562), (-19.822614400706016, 19.108393887931015), (-19.820430597113045, 19.11357116619729), (-19.8209362640348, 19.117077649715384), (-19.819494014775955, 19.115707155910968), (-19.825146744310814, 19.12760240747116), (-19.829906113332754, 19.112804781651676), (-19.817814417581076, 19.124856970738392), (-19.831310553268622, 19.1163120337103), (-19.820660680339188, 19.129738628409996), (-19.81641257798219, 19.12134948729772), (-19.828502027540253, 19.109298413980696), (-19.825420918229383, 19.114941344516865), (-19.82682470786085, 19.11844865448029), (-19.828228851584527, 19.121956849127628), (-19.82043053974894, 19.11921369729339), (-19.82401748255552, 19.111434918902887)]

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
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -9.644962066832704, 10.171038596491371, 91200], # available, low freq relative center, hi freq relative center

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

                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -9.820161403509019, 10.171038596491371, 91200], # available, low freq relative center, hi freq relative center
                    #'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -9.644722807017843, 10.171038596491371, 91200], # available, low freq relative center, hi freq relative center
                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -9.820161403509019, 10.171038596491371, 91200], # available, low freq relative center, hi freq relative center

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

                    # with 0 AWGN and 5.0 aperture and 2 dp and %2f (11 items)
                    #'resample_params_2'    :   [(-16.733783103850328, 17.340170214365344), (-16.741014344172527, 17.3451114258321), (-16.739854636591417, 17.341358395990028), (-16.7372598627519, 17.351429636825287), (-16.732624852026674, 17.336419236237816), (-16.738695263213913, 17.33760644769268), (-16.736100609068444, 17.3476754141916), (-16.733504816581217, 17.357748798205193), (-16.73494168948241, 17.343922273527596), (-16.741288779767046, 17.33087772976046), (-16.737536223895404, 17.333855580471663)]

                    # with 0 AWGN and 5.0 aperture and 6 dp and %6f (12 items)
                    #'resample_params_2'    : [(-16.737037862752004, 17.351207636825393), (-16.733561103850434, 17.33994821436545), (-16.732124016945136, 17.35377138246372), (-16.739632636591523, 17.341136395990134), (-16.73587860906855, 17.347453414191705), (-16.73731422389551, 17.33363358047177), (-16.73240285202678, 17.336197236237922), (-16.733282816581323, 17.3575267982053), (-16.73847326321402, 17.337384447692784), (-16.734719689482517, 17.343700273527702), (-16.740792344172633, 17.344889425832207), (-16.741066779767152, 17.330877279647893)]

                    # with 0 AWGN and 5.0 aperture and 6 dp and %4 %6f (12 items)
                    #'resample_params_2' :[(-16.741066779767152, 17.330877279647893), (-16.733561103850434, 17.33994821436545), (-16.740792344172633, 17.344889425832207), (-16.73731422389551, 17.33363358047177), (-16.73240285202678, 17.336197236237922), (-16.739632636591523, 17.341136395990134), (-16.73847326321402, 17.337384447692784), (-16.737037862752004, 17.351207636825393), (-16.733282816581323, 17.3575267982053), (-16.734719689482517, 17.343700273527702), (-16.732124016945136, 17.35377138246372), (-16.73587860906855, 17.347453414191705)]


                    # with 0 AWGN, 6.0 aperture, TOP 14, 6 dp and %4f %4f (14 items)
                    #'resample_params_2' : [(-16.739632636591523, 17.341136395990134), (-16.737037862752004, 17.351207636825393), (-16.73731422389551, 17.33363358047177), (-16.73240285202678, 17.336197236237922), (-16.733561103850434, 17.33994821436545), (-16.73847326321402, 17.337384447692784), (-16.738197450677717, 17.354962941896247), (-16.736155518491614, 17.33087723672179), (-16.732124016945136, 17.35377138246372), (-16.740792344172633, 17.344889425832207), (-16.734719689482517, 17.343700273527702), (-16.741066779767152, 17.330877279647893), (-16.733282816581323, 17.3575267982053), (-16.73587860906855, 17.347453414191705)]

                    # with 0 AWGN, 6.0 aperture, 6 dp and %4f %4f (13 items)
                    #'resample_params_2' :  [(-16.73731422389551, 17.33363358047177), (-16.740792344172633, 17.344889425832207), (-16.734719689482517, 17.343700273527702), (-16.73587860906855, 17.347453414191705), (-16.737037862752004, 17.351207636825393), (-16.73240285202678, 17.336197236237922), (-16.738197450677717, 17.354962941896247), (-16.733561103850434, 17.33994821436545), (-16.736155518491614, 17.33087723672179), (-16.741066779767152, 17.330877279647893), (-16.739632636591523, 17.341136395990134), (-16.733282816581323, 17.3575267982053), (-16.73847326321402, 17.337384447692784)]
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

                    # with 0 AWGN and 5.0 aperture and 6 dp and %2f %2f (25 items)
                    #'resample_params_2'    : [(-23.98139978573886, 15.090607909223309), (-23.968771463080884, 15.095841582336107), (-23.961278845183642, 15.110188893803752), (-23.978830187134463, 15.089941298245321), (-23.957328096919127, 15.091014686736571), (-23.990759943124658, 15.076423330506486), (-23.9881882680304, 15.072427316745916), (-23.953783597355596, 15.124541241219504), (-23.987781993086628, 15.068432646320844), (-23.986318357364325, 15.07560093936695), (-23.96502548278704, 15.103014608742114), (-23.98000546183357, 15.078774051740993), (-23.96620440049105, 15.0918418201461), (-23.987491510956488, 15.064439318553923), (-23.95358267346728, 15.098184302066784), (-23.994503194076287, 15.069253183754427), (-23.983748814617684, 15.071606056646942), (-23.949836593077407, 15.105355174930082), (-23.972516786237748, 15.090516370393743), (-23.963638200811147, 15.090516365203257), (-23.98771547059914, 15.090637146647168), (-23.993332483172253, 15.0804206882799), (-23.98257460064906, 15.082770489898394), (-23.951019007313562, 15.094185461258121), (-23.995905888609514, 15.084419390744642)]

                    # with 0 AWGN and 5.0 aperture and 6 dp and %4f %4f (53 items)
                    #'resample_params_2'    :  [(-23.95121815423977, 15.120535249184968), (-23.95240071631224, 15.109356916591878), (-23.99310168844113, 15.05409983136019), (-23.96502548278704, 15.103014608742114), (-23.98935990108771, 15.06126561042879), (-23.953783597355596, 15.124541241219504), (-23.98958817147468, 15.087593650031067), (-23.98514460342585, 15.086768271995197), (-23.967382715198937, 15.08511874623855), (-23.954965701840592, 15.113360004006381), (-23.969949319233365, 15.089115608313477), (-23.987827004192013, 15.079597165385849), (-23.994503194076287, 15.069253183754427), (-23.95871259196747, 15.10618601766123), (-23.95753155009743, 15.11736443785253), (-23.98257460064906, 15.082770489898394), (-23.991931115293482, 15.065258725744343), (-23.98771547059914, 15.090635006111825), (-23.978830187134463, 15.089941298245321), (-23.95358267346728, 15.098184302066784), (-23.949836593077407, 15.105355174930082), (-23.963638200811147, 15.090516365203257), (-23.976261452431118, 15.085943304166449), (-23.993332483172253, 15.0804206882799), (-23.98139978573886, 15.090617211548988), (-23.97743718654351, 15.074778956845648), (-23.987955864813785, 15.083594735381212), (-23.9881882680304, 15.072427316745916), (-23.987781993086628, 15.068432646320844), (-23.95614720154049, 15.102184487308477), (-23.98771547059914, 15.090637526742057), (-23.995673306094204, 15.0580913920503), (-23.98139978573886, 15.09062081244906), (-23.957328096919127, 15.091014686736571), (-23.990759943124658, 15.076423330506486), (-23.972516786237748, 15.090516370393743), (-23.9736935811934, 15.081946653990371), (-23.997076137872227, 15.073248985136615), (-23.987972869064834, 15.083594735381212), (-23.98778199293929, 15.079597165385849), (-23.98139978573886, 15.090631115024735), (-23.987966967589728, 15.083594735381212), (-23.947273331701354, 15.101354778342284), (-23.987786394039404, 15.079597165385849), (-23.98139978573886, 15.090606808948223), (-23.98139978573886, 15.090610309823433), (-23.987846208993233, 15.079597165385849), (-23.98781460109103, 15.079597165385849), (-23.98794276153785, 15.083594735381212), (-23.995905888609514, 15.084419390744642), (-23.987866314019357, 15.079597165385849), (-23.98139978573886, 15.090632715424817), (-23.98771547059914, 15.090629334694313)]

                    # with 0 AWGN and 5.0 aperture and 6 dp and %2 %6f (41 items)
                    #'resample_params_2' :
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


                    'resample_params'      : [ocn.RESAMPLE_AVAILABLE,  -22.92793082706794, 16.161013533834648, 63840], # available, low freq relative center, hi freq relative center

                    #'resample_params_2'    : [ (-24.30799354650685, 19.674963958282888), (-16.28632681704289, 23.062044110275338 ), (-25.810136340852296, 16.161013533834648), ( -22.92793082706794, 19.67858546365892), (-22.92793082706794, 19.67858546365892), (-24.31337809264346,  19.67699946715993), (-25.69362305764389, 19.67858546365892) ],


                    # with 0 AWGN and 5.0 aperture and 6 dp and %6 %6f (41 items)
                    #'resample_params_2' :[(-22.913661164096993, 16.194343124733678), (-22.911099060671404, 16.189858216207995), (-22.92498154508894, 16.158681922020378), (-22.928562597908467, 16.17545828516586), (-22.909368816548067, 16.173074383039875), (-22.927544724352856, 16.1631579216305), (-22.929090530335543, 16.150901327999463), (-22.930108827067897, 16.1676355338343), (-22.92188654170627, 16.17876440095256), (-22.91008919776391, 16.173269983973796), (-22.91264995551728, 16.177588478502912), (-22.917774239541586, 16.18655303055357), (-22.919323438169386, 16.17428314180097), (-22.908869032099346, 16.19316283229682), (-22.906309274549585, 16.18867933057686), (-22.91831003065704, 16.161987768727613), (-22.90915564911893, 16.197647949781867), (-22.914200000391702, 16.169769465257104), (-22.915211635943706, 16.18206994701859), (-22.909185256520686, 16.197647949781867), (-22.909327872322137, 16.185374923510835), (-22.90786228686852, 16.176413182111446), (-22.909368764841474, 16.18089324576931), (-22.90916865236977, 16.197647949781867), (-22.924450569006467, 16.183247275187796), (-22.90916705196969, 16.197647949781867), (-22.90731559011533, 16.205439148153573), (-22.920871787682017, 16.16646397816976), (-22.90530387276408, 16.173270059996867), (-22.916761257897406, 16.17327005800007), (-22.90915084791868, 16.197647949781867), (-22.925998070808873, 16.173320315787123), (-22.909344076373145, 16.185374923510835), (-22.923434467566494, 16.170941800142145), (-22.925998070808873, 16.173332718888105), (-22.925998070808873, 16.17333141856284), (-22.909291463219915, 16.185374923510835), (-22.909288762544747, 16.185374923510835), (-22.90929476404517, 16.185374923510835), (-22.925998070808873, 16.173338520338348), (-22.925998070808873, 16.173328617862808)]


                    # with 0 AWGN, 5.0 aperture, TOP 20 6 dp and %4f %4f (20 items)
                    #'resample_params_2' :  [(-22.906309274549585, 16.18867933057686), (-22.91008919776391, 16.173269983973796), (-22.920871787682017, 16.16646397816976), (-22.916761257897406, 16.17327005800007), (-22.928562597908467, 16.17545828516586), (-22.92188654170627, 16.17876440095256), (-22.91264995551728, 16.177588478502912), (-22.90786228686852, 16.176413182111446), (-22.909368764841474, 16.18089324576931), (-22.909368816548067, 16.173074383039875), (-22.92498154508894, 16.158681922020378), (-22.91831003065704, 16.161987768727613), (-22.923434467566494, 16.170941800142145), (-22.914200000391702, 16.169769465257104), (-22.911099060671404, 16.189858216207995), (-22.917774239541586, 16.18655303055357), (-22.930108827067897, 16.1676355338343), (-22.929090530335543, 16.150901327999463), (-22.927544724352856, 16.1631579216305), (-22.915211635943706, 16.18206994701859)]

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

                    # with 0 AWGN and 5.0 aperture and 6 dp and %2 %6f (3 items)
                    #'resample_params_2' :[(-16.367071670454152, 18.88198448487583), (-16.35994201023709, 18.88557003685446), (-16.387923801910574, 18.86048791708936)]

                    # with 0 AWGN and 5.0 aperture and 6 dp and %4 %6f (3 items)
                    #'resample_params_2' : [(-16.35994201023709, 18.88557003685446), (-16.387923801910574, 18.86048791708936), (-16.367071670454152, 18.88198448487583)]

                    # with 0 AWGN and 5.0 aperture and 6 dp and %6 %6f (4 items)
                    #'resample_params_2' : [(-16.387923801910574, 18.86048791708936), (-16.35994201023709, 18.88557003685446), (-16.367071670454152, 18.88198448487583), (-16.395057309588537, 18.85689910085557)]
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
