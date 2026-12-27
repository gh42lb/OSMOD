#!/usr/bin/env python

import time
import debug as db
import constant as cn
import osmod_constant as ocn
import wave
import sys
import csv
import random
import FreeSimpleGUI as sg
import numpy as np
import colorsys
import ctypes
import gc
import threading
import math

from queue import Queue

from osmod_test import OsmodTest

from scipy.interpolate import splrep, splev

from scipy.stats import zscore

from osmod_c_interface import ptoc_float_array

"""
MIT License

Copyright (c) 2022-2026 Lawrence Byng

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

class OsmodSonic(object):

  debug = db.Debug(ocn.DEBUG_OSMOD_MAIN)
  osmod = None
  window = None
  continuous = True
  #continuous = False

  def __init__(self, osmod):  
    self.debug = db.Debug(ocn.DEBUG_INFO)
    self.debug.info_message("__init__")
    self.osmod = osmod
    self.kernel_thread_initialized = False
    self.KernelQueue = Queue()
    self.kernelInitialized = False

  def getKernelQueue(self):
    return self.KernelQueue

  def pushKernelQueue(self, data):    
    self.KernelQueue.put(data)

  def popKernelQueue(self):
    return self.KernelQueue.get_nowait()

  def resetKernelQueue(self):
    self.KernelQueue = Queue()

  def isKernelQueueEmpty(self):
    return self.KernelQueue.empty()

  def setMode(self, mode):
    self.mode = mode

  def getMode(self):
    return self.mode

  def send_threaded(self, window, values, form_gui):
    self.debug.info_message("send_threaded()")
    try:
      #self.t1_decoder = threading.Thread(target=self.send, args=(window, values, form_gui, ))
      if self.kernel_thread_initialized == False:
        self.t1_decoder = threading.Thread(target=self.kernelLoop, args=(window, values, form_gui, ))
        self.t1_decoder.start()
        self.kernel_thread_initialized = True
        self.osmod.startTimer('init')

    except:
      sys.stdout.write("Exception in send_threaded: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def kernelLoop(self, window, values, form_gui):
    self.debug.info_message("kernelLoop()")
    try:

      def reinitialize():
        if self.kernelInitialized == True:
          self.terminate()
          self.kernelInitialized = False
        initialize()

      def initialize():
        """ initialize kernel """

        if self.kernelInitialized == False:
          self.kernelInitialized = True
          self.osmod.set_sd_blocksize_tx()
          self.osmod.set_sd_blocksize_rx()
          self.osmod.set_symbol_blocksize_rx()
          use_existing_txblocks = False
          input_device  = form_gui.window['combo_main_modem_input_device'].get()
          output_device = form_gui.window['combo_main_modem_output_device'].get()
          self.initialize(input_device, output_device, self.osmod.getTxSampleRate(), self.osmod.get_sd_blocksize_tx() )

          separation_override = self.osmod.getSliderCarrierSeparation()
          self.watch_frequency = self.osmod.calcCarrierFrequencies(self.osmod.center_frequency, separation_override)[0]

          if self.continuous: 
            self.startInputStream()

          return

      """ initialize kernel """
      initialize()
      previous_tx_sample_rate = self.osmod.getTxSampleRate()
      previous_rx_sample_rate = self.osmod.getRxSampleRate()
      if self.continuous: 
        spectralDensityDisplayEnabled = True
      else:
        spectralDensityDisplayEnabled = False

      """
      if self.kernelInitialized == False:
        self.kernelInitialized = True
        self.osmod.set_sd_blocksize_tx()
        self.osmod.set_sd_blocksize_rx()
        self.osmod.set_symbol_blocksize_rx()
        use_existing_txblocks = False
        input_device  = form_gui.window['combo_main_modem_input_device'].get()
        output_device = form_gui.window['combo_main_modem_output_device'].get()
        self.debug.info_message("input_device: " + str(input_device))
        self.debug.info_message("output_device: " + str(output_device))
        self.initialize(input_device, output_device, self.osmod.getTxSampleRate(), self.osmod.get_sd_blocksize_tx() )
      """


      """ main kernel loop """
      kernel_loop_active = True
      while kernel_loop_active:
        if self.isKernelQueueEmpty():

          if spectralDensityDisplayEnabled:
          #if self.continuous: 
            block = self.getLastSdBlock() 
            present_freq, present_mag, fft_output, data_len, fdd = self.osmod.modulation_object.getIsSignalPresent(block, self.watch_frequency + 0.5, 5)
            self.osmod.form_gui.window['text_input_signal_magnitude_passband'].update(f"Magnitude: {present_mag:.3f}")
            self.osmod.form_gui.spectralDensityQueue.put(fdd)

          time.sleep(1)

        else:
          #if self.osmod.getTxSampleRate() != previous_tx_sample_rate or self.osmod.getRxSampleRate() != previous_rx_sample_rate:
          #  reinitialize()
          #  previous_tx_sample_rate = self.osmod.getTxSampleRate()
          #  previous_rx_sample_rate = self.osmod.getRxSampleRate()

          kernel_action = self.popKernelQueue()
          #self.debug.info_message("kernel_action: " + str(kernel_action))

          if kernel_action == ocn.KERNEL_TX_NOW:

            if self.continuous: 
              spectralDensityDisplayEnabled = True

            separation_override = self.osmod.getSliderCarrierSeparation()
            self.watch_frequency = self.osmod.calcCarrierFrequencies(self.osmod.center_frequency, separation_override)[0]
            gc.disable()

            self.osmod.form_gui.TxStatusActive()

            num_sd_blocks = self.tx_now(window, values, form_gui)

            self.osmod.form_gui.window['ml_txrx_sendtext'].update(value="")
            self.osmod.form_gui.window['cb_time_sync_queue_msg'].update(False)

            self.startOutputStream()

            #time.sleep(num_sd_blocks + 1)

            timer = 0
            resume_decode_after_transmit = False
            while timer < num_sd_blocks + 1:
              if self.isKernelQueueEmpty():
                time.sleep(1)
                timer = timer + 1
              else:
                kernel_action = self.popKernelQueue()
                if kernel_action == ocn.KERNEL_TX_STOP:
                  timer = num_sd_blocks + 1
                elif kernel_action == ocn.KERNEL_RX_SQUELCH:
                  resume_decode_after_transmit = True

            self.stopOutputStream()

            self.osmod.form_gui.TxStatusInactive()

            gc.enable()
            gc.collect()

            #if form_gui.osmod.getTimeSyncMultiSection() and form_gui.osmod.getTxTimeSyncRemainder() != "":
            if form_gui.osmod.getTimeSyncMultiSection() and form_gui.osmod.getTxTimeSyncRemainder() != "":
              form_gui.window['text_multi_frame_remainder'].update(form_gui.osmod.getTxTimeSyncRemainder() + form_gui.osmod.modulation_object.getTranslatedCallsign())
            else:
              form_gui.window['text_multi_frame_remainder'].update("")

            #if resume_decode_after_transmit == True:             
            #if True: #always start listening after Tx
            if form_gui.window['cb_enable_squelch_rx_processing'].get():
              self.pushKernelQueue(ocn.KERNEL_RX_SQUELCH)
              self.send_threaded(window, values, form_gui)


          elif kernel_action == ocn.KERNEL_TX_BEACON_GENERAL:

            if self.continuous: 
              spectralDensityDisplayEnabled = True

            gc.disable()

            mode = form_gui.window['combo_main_modem_prod_modes'].get()
            locator = form_gui.window['in_locator_grid_square'].get().strip().upper()
            send_text = "BG(" + locator + ")"
            self.tx_message(send_text, mode, window, values, form_gui, False)

            gc.enable()
            gc.collect()


          elif kernel_action == ocn.KERNEL_TXRX_BEACON_GENERAL:

            if self.continuous: 
              spectralDensityDisplayEnabled = True

            gc.disable()

            mode = form_gui.window['combo_main_modem_prod_modes'].get()
            locator = form_gui.window['in_locator_grid_square'].get().strip().upper()
            send_text = "BG(" + locator + ")"
            self.tx_message(send_text, mode, window, values, form_gui, True)

            gc.enable()
            gc.collect()




          elif kernel_action == ocn.KERNEL_RX_SQUELCH:

            if self.continuous: 
              spectralDensityDisplayEnabled = True

            separation_override = self.osmod.getSliderCarrierSeparation()
            self.watch_frequency = self.osmod.calcCarrierFrequencies(self.osmod.center_frequency, separation_override)[0]
            gc.disable()
            bufferStart = self.getRxBufferStart()

            if self.continuous == False:
              self.startInputStream()
            self.rx_squelch(window, values, form_gui, bufferStart, 24)
            if self.continuous == False:
              self.stopInputStream()
            gc.enable()
            gc.collect()

          elif kernel_action == ocn.KERNEL_TXRX_NOW:

            if self.continuous: 
              spectralDensityDisplayEnabled = True

            separation_override = self.osmod.getSliderCarrierSeparation()
            self.watch_frequency = self.osmod.calcCarrierFrequencies(self.osmod.center_frequency, separation_override)[0]
            gc.disable()
            bufferStart = self.getRxBufferStart()
            self.txrx_now(window, values, form_gui, bufferStart)

            if self.continuous: 
              self.stopOutputStream()
            else:
              self.stopStream()

            gc.enable()
            gc.collect()

            if form_gui.osmod.getTimeSyncMultiSection() and form_gui.osmod.getTxTimeSyncRemainder() != "":
              form_gui.window['text_multi_frame_remainder'].update(form_gui.osmod.getTxTimeSyncRemainder() + form_gui.osmod.modulation_object.getTranslatedCallsign())
            else:
              form_gui.window['text_multi_frame_remainder'].update("")

            #if True: #always start listening after Tx
            if form_gui.window['cb_enable_squelch_rx_processing'].get():
              self.pushKernelQueue(ocn.KERNEL_RX_SQUELCH)
              self.send_threaded(window, values, form_gui)


            """
          elif kernel_action == ocn.KERNEL_TX_STOP:
            if self.continuous: 
              self.stopOutputStream()
            else:
              self.stopStream()
            """

          elif kernel_action == ocn.KERNEL_SDD_STOP:
            self.debug.info_message("KERNEL_SDD_STOP")
            if self.continuous: 
              spectralDensityDisplayEnabled = False


          elif kernel_action == ocn.KERNEL_RX_BEACON:
            if self.continuous: 
              spectralDensityDisplayEnabled = True

            separation_override = self.osmod.getSliderCarrierSeparation()
            self.watch_frequency = self.osmod.calcCarrierFrequencies(self.osmod.center_frequency, separation_override)[0]
            gc.disable()

            bufferStart = self.getRxBufferStart()

            timer_interval = form_gui.window['combo_settings_beacon_timer_interval'].get()
            if timer_interval == "5 Minutes":
              rxData, fdd, cancelled = self.rx_fixed_block_count(window, values, form_gui, bufferStart, 30) 
            elif timer_interval == "10 Minutes":
              rxData, fdd, cancelled = self.rx_fixed_block_count(window, values, form_gui, bufferStart, 85) 
            elif timer_interval == "15 Minutes":
              rxData, fdd, cancelled = self.rx_fixed_block_count(window, values, form_gui, bufferStart, 30) 
            elif timer_interval == "30 Minutes":
              rxData, fdd, cancelled = self.rx_fixed_block_count(window, values, form_gui, bufferStart, 85) 
            elif timer_interval == "45 Minutes":
              rxData, fdd, cancelled = self.rx_fixed_block_count(window, values, form_gui, bufferStart, 30) 

            self.decodeData(form_gui, values, rxData, fdd)

            gc.enable()
            gc.collect()

            form_gui.form_events.beacon_trigger_time = form_gui.form_events.getNextTimeIncrementBeacon(window, values, form_gui)


          elif kernel_action == ocn.KERNEL_TX_TIME_SYNC:
            self.tx_time_sync()

          elif kernel_action == ocn.KERNEL_RX_TIME_SYNC:
            #self.rx_time_sync()
            if self.continuous: 
              spectralDensityDisplayEnabled = True

            separation_override = self.osmod.getSliderCarrierSeparation()
            self.watch_frequency = self.osmod.calcCarrierFrequencies(self.osmod.center_frequency, separation_override)[0]
            gc.disable()

            bufferStart = self.getRxBufferStart()
            #rxData, fdd = self.rx_fixed_block_count(window, values, form_gui, bufferStart, num_sd_blocks)

            timer_interval = form_gui.window['option_syncmsg_timer_interval'].get()
            if timer_interval == "20 Seconds":
              rxData, fdd, cancelled = self.rx_fixed_block_count(window, values, form_gui, bufferStart, 15) 
            elif timer_interval == "30 Seconds":
              rxData, fdd, cancelled = self.rx_fixed_block_count(window, values, form_gui, bufferStart, 22) 
            elif timer_interval == "1 Minute":
              rxData, fdd, cancelled = self.rx_fixed_block_count(window, values, form_gui, bufferStart, 45) 

            self.decodeData(form_gui, values, rxData, fdd)

            gc.enable()
            gc.collect()

            form_gui.form_events.sync_trigger_time = form_gui.form_events.getNextTimeIncrementSync(window, values, form_gui)

          elif kernel_action == ocn.KERNEL_RE_DECODE:
            self.debug.info_message("KERNEL_RE_DECODE")

            self.re_decode(window, values, form_gui)


          elif kernel_action == ocn.KERNEL_REINITIALIZE:
            self.debug.info_message("KERNEL_REINITIALIZE")

            while form_gui.txwindowQueue.empty() == False:
              form_gui.txwindowQueue.get_nowait()
            mode = self.getMode()
            self.osmod.setInitializationBlock(mode)

            if self.osmod.getTxSampleRate() != previous_tx_sample_rate or self.osmod.getRxSampleRate() != previous_rx_sample_rate:
              reinitialize()
              previous_tx_sample_rate = self.osmod.getTxSampleRate()
              previous_rx_sample_rate = self.osmod.getRxSampleRate()

          elif kernel_action == ocn.KERNEL_EXIT:
            kernel_loop_active = False


      """ exit kernel """
      if self.kernelInitialized == True:
        self.terminate()

    except:
      sys.stdout.write("Exception in kernelLoop: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def tx_message(self, send_text, mode, window, values, form_gui, receive):
    self.debug.info_message("tx_message()")
    try:
      #cancelled = False
      self.osmod.form_gui.TxStatusActive()

      txblocks = self.osmod.createTxBlocks(mode, values, self.osmod.getSliderAwgn(),int(form_gui.window['combo_text_options'].get().split(':')[0]),self.osmod.getSliderCarrierSeparation(), self.osmod.getSliderAmplitude(), False, send_text)

      txblocks = txblocks * (2**3 - 1) / np.max(np.abs(txblocks))
      txblocks = txblocks.astype(np.float32)
      txblocks = txblocks * self.osmod.getOutputGain()

      self.sendTxBuffer(txblocks)
      num_sd_blocks = int(math.ceil(len(txblocks) / self.osmod.get_sd_blocksize_tx()))

      self.startOutputStream()

      if receive:
        if self.continuous: 
          bufferStart = self.getRxBufferStart()
          #self.startOutputStream()
        #else:
        #  self.startStream()

        rxData, fdd, cancelled = self.rx_fixed_block_count(window, values, form_gui, bufferStart, num_sd_blocks)
        #form_gui.TxStatusInactive()

        if not cancelled:
          self.decodeData(form_gui, values, rxData, fdd)
      else:

        #"""
        for _ in range(num_sd_blocks):

          if self.isKernelQueueEmpty():
            time.sleep(1)
          else:
            kernel_action = self.popKernelQueue()
            if kernel_action == ocn.KERNEL_TX_STOP:
              #cancelled = True
              break
            time.sleep(1)
        #"""
        #time.sleep(num_sd_blocks + 1)


      self.stopOutputStream()

      self.osmod.form_gui.TxStatusInactive()

    except:
      sys.stdout.write("Exception in tx_message: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def tx_now(self, window, values, form_gui):
    self.debug.info_message("tx_now()")

    try:
      self.osmod.useProdMode()
      mode = form_gui.window['combo_main_modem_prod_modes'].get()

      self.osmod.setInitializationBlock(mode)
      use_existing_txblocks = False

      if use_existing_txblocks == False:
        noise = self.osmod.getSliderAwgn()

        text_num = int(form_gui.window['combo_text_options'].get().split(':')[0])
        amplitude = self.osmod.getSliderAmplitude()
        carrier_separation_override = self.osmod.getSliderCarrierSeparation()

        use_preset_message = form_gui.window['cb_use_preset_message'].get()
        if use_preset_message:
          txblocks = self.osmod.createTxBlocks(mode, values, noise, text_num, carrier_separation_override, amplitude, True, "")
        else:
          send_text = form_gui.window['ml_txrx_sendtext'].get()
          txblocks = self.osmod.createTxBlocks(mode, values, noise, text_num, carrier_separation_override, amplitude, False, send_text)

      #txblocks = txblocks * (2**3 - 1) / np.max(np.abs(txblocks))
      txblocks = txblocks * (2**3 - 1) / np.max(np.abs(txblocks[2000:])) # bypass click at start of signal

      txblocks = txblocks.astype(np.float32)

      txblocks = txblocks * self.osmod.getOutputGain()
      self.debug.info_message("getOutputGain() : " + str(self.osmod.getOutputGain()))


      show_czt_frequencies = self.osmod.form_gui.window['cb_test_show_czt_frequencies'].get()
      if show_czt_frequencies:
        self.debug.info_message("TEST CODE show_czt_frequencies in tx_now ...")
        self.debug.info_message("FREQUENCY LO WITH RESOLVER: " + str(self.osmod.modulation_object.resolveFrequencyToNDP(txblocks, 1, self.osmod.getCenterFrequency() - (self.osmod.carrier_separation / 2), 1.5, 10, 0, 12, 1000, self.osmod.getTxSampleRate()) - self.osmod.getCenterFrequency()))
        self.debug.info_message("FREQUENCY HI WITH RESOLVER: " + str(self.osmod.modulation_object.resolveFrequencyToNDP(txblocks, 1, self.osmod.getCenterFrequency() + (self.osmod.carrier_separation / 2), 1.5, 10, 0, 12, 1000, self.osmod.getTxSampleRate()) - self.osmod.getCenterFrequency()))


      self.sendTxBuffer(txblocks)

      return int(math.ceil(len(txblocks) / self.osmod.get_sd_blocksize_tx()))
    except:
      sys.stdout.write("Exception in tx_now: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def txrx_now(self, window, values, form_gui, bufferStart):
    self.debug.info_message("txrx_now()")

    try:
      form_gui.TxStatusActive()

      num_sd_blocks = self.tx_now(window, values, form_gui)

      form_gui.window['ml_txrx_sendtext'].update(value="")
      form_gui.window['cb_time_sync_queue_msg'].update(False)

      if self.continuous: 
        bufferStart = self.getRxBufferStart()
        self.startOutputStream()
      else:
        self.startStream()

      rxData, fdd, cancelled = self.rx_fixed_block_count(window, values, form_gui, bufferStart, num_sd_blocks)
      form_gui.TxStatusInactive()

      if not cancelled:
        self.decodeData(form_gui, values, rxData, fdd)

    except:
      sys.stdout.write("Exception in tx_now: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def rx_squelch(self, window, values, form_gui, bufferStart, num_sd_blocks):
    self.debug.info_message("rx_squelch()")

    try:
      rxData = None

      squelch_activate   = self.osmod.getSignalSquelch()
      squelch_deactivate = self.osmod.getSignalSquelchReset()
      sd_blocks_min = 6 # message must be a minimum of 6 seconds (blocks) long

      search_span = window['combo_searchspan_selector'].get()
      if search_span == 'Off':
        search_delta = 20
      elif search_span == '+- 50 Hz':
        search_delta = 50
      elif search_span == '+- 100 Hz':
        search_delta =  100

      self.osmod.setDecoderRunning(True)
      form_gui.RxStatusActive()

      while self.osmod.getDecoderRunning() == True:
        self.debug.info_message("waiting for message to decode...")

        detected_message = False
        rx_message_complete = False

        while self.osmod.getDecoderRunning() == True and rx_message_complete == False:
          block = self.getLastSdBlock()
          #present_freq, present_mag, fft_output, data_len, fdd = self.osmod.modulation_object.getIsSignalPresent(block, self.watch_frequency + 0.5, 5)
          present_freq, present_mag, fft_output, data_len, fdd = self.osmod.modulation_object.getIsSignalPresent(block, self.osmod.getCenterFrequency(), search_delta)

          if detected_message == False:
            if present_mag > squelch_activate:
              self.debug.info_message("possible message...")
              bufferStart = self.getRxBufferStart()

              bufferStart = (bufferStart + 798) % 800
              num_sd_blocks = 0
              self.debug.info_message("bufferStart: " + str(bufferStart) )
              detected_message = True
          else: #if detected_message == True
            if present_mag < squelch_deactivate:
              if num_sd_blocks < sd_blocks_min:
                self.debug.info_message("signal too short...cancel")
                detected_message = False
              else:
                self.debug.info_message("have message to decode")
                rx_message_complete = True

          self.osmod.form_gui.spectralDensityQueue.put(fdd)
          time.sleep(1)
          num_sd_blocks = num_sd_blocks + 1

        if self.osmod.getDecoderRunning() == True:
          self.debug.info_message("decoding message...")

          rxData = self.getRxBuffer(bufferStart, num_sd_blocks)

          form_gui.DecodeStatusActive()
          self.processRxData(values, rxData, fdd)
          form_gui.DecodeStatusInactive()

      form_gui.RxStatusInactive()

      return rxData, fdd

    except:
      sys.stdout.write("Exception in send: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def rx_fixed_block_count(self, window, values, form_gui, bufferStart, num_sd_blocks):
    self.debug.info_message("rx_fixed_block_count()")

    try:
      cancelled = False

      form_gui.RxStatusActive()

      for _ in range(num_sd_blocks):
        block = self.getLastSdBlock()
        present_freq, present_mag, fft_output, data_len, fdd = self.osmod.modulation_object.getIsSignalPresent(block, self.osmod.getCenterFrequency(), 20)
        self.osmod.form_gui.window['text_input_signal_magnitude_passband'].update(f"Magnitude: {present_mag:.3f}")
        self.osmod.form_gui.spectralDensityQueue.put(fdd)

        if self.isKernelQueueEmpty():
          time.sleep(1)
        else:
          kernel_action = self.popKernelQueue()
          if kernel_action == ocn.KERNEL_TX_STOP:
            cancelled = True
            break

          time.sleep(1)


      form_gui.RxStatusInactive()

      self.debug.info_message("count complete" )
      self.debug.info_message("bufferStart: " + str(bufferStart) )

      rxData = self.getRxBuffer(bufferStart, num_sd_blocks)

      self.debug.info_message("getRxBuffer complete" )

      return rxData, fdd, cancelled

    except:
      sys.stdout.write("Exception in send: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def decodeData(self, form_gui, values, rxData, fdd):
    self.debug.info_message("decodeData")
    try:
      form_gui.DecodeStatusActive()

      self.processRxData(values, rxData, fdd)

      form_gui.DecodeStatusInactive()

    except:
      sys.stdout.write("Exception in decodeData: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def sendTxBuffer(self, txblocks):
    try:
      c_blocks = ptoc_float_array(txblocks)

      self.osmod.compiled_lib.buffer_tx_data.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
      self.osmod.compiled_lib.buffer_tx_data.restype = ctypes.c_int
      self.osmod.compiled_lib.buffer_tx_data(c_blocks, len(txblocks))

    except:
      sys.stdout.write("Exception in sendTxBuffer: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def getRxBufferStart(self):
    try:
      self.osmod.compiled_lib.get_intput_buffer_start.argtypes = []
      self.osmod.compiled_lib.get_intput_buffer_start.restype = ctypes.c_int
      buffer_start = self.osmod.compiled_lib.get_intput_buffer_start()

      return buffer_start
    except:
      sys.stdout.write("Exception in getRxBufferStart: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def getRxBuffer(self, buffer_start, num_sd_blocks):
    try:
      self.debug.info_message("buffer_start: " + str(buffer_start))
      self.debug.info_message("num_sd_blocks: " + str(num_sd_blocks))


      #rxblocks = np.zeros((num_sd_blocks * self.osmod.getRxSampleRate(),), dtype = np.float32)
      #rxblocks = np.zeros((num_sd_blocks * self.osmod.get_sd_blocksize_rx(),), dtype = np.float32)
      rxblocks = np.zeros((num_sd_blocks * self.osmod.get_sd_blocksize_rx(),), dtype = np.float32, order='C')
      c_blocks = ptoc_float_array(rxblocks)

      self.osmod.compiled_lib.get_rx_data.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int]
      self.osmod.compiled_lib.get_rx_data.restype = ctypes.c_int
      self.osmod.compiled_lib.get_rx_data(c_blocks, buffer_start, num_sd_blocks)

      return rxblocks
    except:
      sys.stdout.write("Exception in getRxBuffer: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def getLastSdBlock(self):
    try:
      rxblocks = np.zeros((1 * self.osmod.get_sd_blocksize_rx(),), dtype = np.float32)
      c_blocks = ptoc_float_array(rxblocks)

      self.osmod.compiled_lib.get_last_sd_block.argtypes = [ctypes.POINTER(ctypes.c_float)]
      self.osmod.compiled_lib.get_last_sd_block.restype = ctypes.c_int
      self.osmod.compiled_lib.get_last_sd_block(c_blocks)

      return rxblocks
    except:
      sys.stdout.write("Exception in getLastSdBlock: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")




  def startStream(self):
    try:
      self.osmod.compiled_lib.startStream.argtypes = []
      self.osmod.compiled_lib.startStream.restype = ctypes.c_int
      self.osmod.compiled_lib.startStream()

    except:
      sys.stdout.write("Exception in startStream: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

  def startOutputStream(self):
    try:
      self.osmod.compiled_lib.startOutputStream.argtypes = []
      self.osmod.compiled_lib.startOutputStream.restype = ctypes.c_int
      self.osmod.compiled_lib.startOutputStream()

    except:
      sys.stdout.write("Exception in startOutputStream: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

  def startInputStream(self):
    try:
      self.osmod.compiled_lib.startInputStream.argtypes = []
      self.osmod.compiled_lib.startInputStream.restype = ctypes.c_int
      self.osmod.compiled_lib.startInputStream()

    except:
      sys.stdout.write("Exception in startInputStream: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def stopStream(self):
    try:
      self.osmod.compiled_lib.stopStream.argtypes = []
      self.osmod.compiled_lib.stopStream.restype = ctypes.c_int
      self.osmod.compiled_lib.stopStream()

    except:
      sys.stdout.write("Exception in stopStream: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

  def stopOutputStream(self):
    try:
      self.osmod.compiled_lib.stopOutputStream.argtypes = []
      self.osmod.compiled_lib.stopOutputStream.restype = ctypes.c_int
      self.osmod.compiled_lib.stopOutputStream()

    except:
      sys.stdout.write("Exception in stopOutputStream: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

  def stopInputStream(self):
    try:
      self.osmod.compiled_lib.stopInputStream.argtypes = []
      self.osmod.compiled_lib.stopInputStream.restype = ctypes.c_int
      self.osmod.compiled_lib.stopInputStream()

    except:
      sys.stdout.write("Exception in stopInputStream: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def terminate(self):
    try:
      self.osmod.compiled_lib.terminate.argtypes = []
      self.osmod.compiled_lib.terminate.restype = ctypes.c_int
      self.osmod.compiled_lib.terminate()

    except:
      sys.stdout.write("Exception in terminate: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")



  def getMagnitudeFrame(self):
    try:
      self.osmod.compiled_lib.getFrame.argtypes = []
      self.osmod.compiled_lib.getFrame.restype = ctypes.c_int
      self.osmod.compiled_lib.getFrame()

    except:
      sys.stdout.write("Exception in getMagnitudeFrame: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def initialize(self, inputDeviceName, outputDeviceName, sample_rate, sd_blocksize):
    self.debug.info_message("initialize()")
    try:
      #sd_blocksize = self.osmod.get_sd_blocksize_tx()

      c_inputDeviceName = ctypes.c_char_p(inputDeviceName.encode('utf-8'))
      c_outputDeviceName = ctypes.c_char_p(outputDeviceName.encode('utf-8'))

      self.osmod.compiled_lib.initialize.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
      self.osmod.compiled_lib.initialize.restype = ctypes.c_int
      self.osmod.compiled_lib.initialize(c_inputDeviceName, c_outputDeviceName, sample_rate, sd_blocksize)
      #self.osmod.compiled_lib.initialize(c_inputDeviceName, c_outputDeviceName, min(sample_rate, 48000), sd_blocksize)
    except:
      sys.stdout.write("Exception in initialize: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def processRxData(self, values, multi_block, fdd):

    try:


      def decode_it(mode):
        nonlocal multi_block

        saved_multi_block_decodes = multi_block.copy()

        self.osmod.crc_decode_history = []

        decode_it_inner(mode)

        auto_correct_1 = self.osmod.form_gui.window['cb_enable_block_level_resample_auto_correct'].get()
        auto_correct_2 = self.osmod.form_gui.window['cb_enable_auto_correct_frequency_only'].get()
        auto_correct_alternative_enabled = self.osmod.form_gui.window['cb_enable_auto_correct_alternative'].get()

        self.debug.info_message("auto_correct_1: " + str(auto_correct_1))
        self.debug.info_message("auto_correct_2: " + str(auto_correct_2))
        self.debug.info_message("decode_failed_crc_check: " + str(self.osmod.decode_failed_crc_check))
        self.debug.info_message("resample_params_2: " + str(self.osmod.resample_params_2))

        saved_crc_segments = 0
        max_segments = max(1, self.osmod.decode_max_segments)
        saved_params = (0,0)
        saved_message = ""

        if auto_correct_1 or auto_correct_2:
          if auto_correct_alternative_enabled and (self.osmod.decode_failed_crc_check == True or self.osmod.decode_num_segments_passed_crc_check != max_segments) and self.osmod.resample_params_2 != []:
            if self.osmod.decode_failed_crc_check == False:
              saved_params = (self.osmod.resample_params[1], self.osmod.resample_params[2])
              saved_crc_segments = self.osmod.decode_num_segments_passed_crc_check
              saved_message = self.osmod.last_received_message

            lds_converge_option = self.osmod.form_gui.window['combo_lds_converge_options'].get()
            continue_loop = True
            time_a = time.perf_counter() 
            calc_lds_params = self.osmod.form_gui.window['cb_calc_lds_params'].get()
            if calc_lds_params:
              continue_loop = False

            while continue_loop and self.osmod.decode_num_segments_passed_crc_check != max_segments:

              for decode_count in range (0, len(self.osmod.resample_params_2)):
                first_param = self.osmod.resample_params_2[decode_count][0]
                second_param = self.osmod.resample_params_2[decode_count][1]
                self.osmod.resample_params = [ocn.RESAMPLE_AVAILABLE, first_param, second_param, self.osmod.resample_params[3]]

                multi_block = saved_multi_block_decodes.copy()

                try:
                   decode_it_inner("")
                except:
                  self.debug.error_message("Ignore error: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ))
                  self.osmod.decode_failed_crc_check = True
                  self.osmod.decode_max_segments = 0

                max_segments = max(1, self.osmod.decode_max_segments)

                self.debug.info_message("decode_count: " + str(decode_count))


                if self.osmod.decode_failed_crc_check == False:
                  if self.osmod.decode_num_segments_passed_crc_check == max_segments:
                    break

                  if self.osmod.decode_num_segments_passed_crc_check > saved_crc_segments:
                    saved_crc_segments = self.osmod.decode_num_segments_passed_crc_check
                    saved_params = (first_param, second_param)
                    saved_message = self.osmod.last_received_message

                  if lds_converge_option == "25%":
                    self.debug.info_message("testing 25%")
                    if self.osmod.decode_num_segments_passed_crc_check == max_segments * 0.25:
                      continue_loop = False
                      break
                  elif lds_converge_option == "50%":
                    self.debug.info_message("testing 50%")
                    if self.osmod.decode_num_segments_passed_crc_check == max_segments * 0.50:
                      continue_loop = False
                      break
                  elif lds_converge_option == "75%":
                    self.debug.info_message("testing 75%")
                    if self.osmod.decode_num_segments_passed_crc_check == max_segments * 0.75:
                      continue_loop = False
                      break


                time_b = time.perf_counter()
                elapsed = time_b - time_a
                if lds_converge_option == "5 Seconds":
                  self.debug.info_message("testing 5 Seconds")
                  if elapsed > 5:
                    continue_loop = False
                    break
                elif lds_converge_option == "10 Seconds":
                  self.debug.info_message("testing 10 Seconds")
                  if elapsed > 10:
                    continue_loop = False
                    break
                elif lds_converge_option == "30 Seconds":
                  self.debug.info_message("testing 30 Seconds")
                  if elapsed > 30:
                    continue_loop = False
                    break


                if self.osmod.decode_failed_crc_check == False:
                  if self.osmod.decode_num_segments_passed_crc_check == max_segments:
                    continue_loop = False
                    break

                  if self.osmod.decode_num_segments_passed_crc_check > saved_crc_segments:
                    saved_crc_segments = self.osmod.decode_num_segments_passed_crc_check
                    saved_params = (first_param, second_param)
                    saved_message = self.osmod.last_received_message


                self.debug.info_message("getConvergeOptionsLDS: " + str(self.osmod.getConvergeOptionsLDS() ))
                if self.osmod.getConvergeOptionsLDS() == "Stop":
                  self.debug.info_message("terminating loop")
                  continue_loop = False
                  break


            self.debug.info_message("max_segments: " + str(max_segments))
            self.debug.info_message("saved_params: " + str(saved_params))
            if self.osmod.decode_num_segments_passed_crc_check != max_segments and saved_params != (0,0):
              self.debug.info_message("redisplay best result")

              self.debug.info_message("self.osmod.best_fragments: " + str(self.osmod.best_fragments))

              reconstituted_message = ''
              fragments = self.osmod.best_fragments
              for frag_count in range(0, len(fragments)):
                fragment = fragments[frag_count]
                reconstituted_message = reconstituted_message + fragment

              self.osmod.displayReceivedMessage(reconstituted_message, True, True, True)

            self.osmod.test_signal = []

            self.debug.info_message("solve history: " + str(self.osmod.crc_decode_history ))
            self.debug.info_message("lds_ratio_history: " + str(self.osmod.lds_ratio_history ))
            self.debug.info_message("fs_history: " + str(self.osmod.fs_history ))




      def decode_it_inner(mode):
        nonlocal multi_block

        """ adjust for doppler shift """
        multi_block = self.osmod.modulation_object.adjustFrequencyShiftAndDopplerShiftSR(multi_block, values, self.osmod.center_frequency, self.osmod.getTxSampleRate())

        if mode != '':
          self.osmod.setInitializationBlock(mode)
        frequency = self.osmod.calcCarrierFrequenciesSR(self.osmod.center_frequency, separation_override, self.osmod.getRxSampleRate())

        """ filter the input signal """
        multi_block = self.osmod.modulation_object.apply_filterSR(multi_block, self.osmod.rx_filter, self.osmod.center_frequency, self.osmod.getRxSampleRate())
        multi_block = self.osmod.modulation_object.apply_filterSR(multi_block, self.osmod.rx_filter2, self.osmod.center_frequency, self.osmod.getRxSampleRate())

        use_hifi_rx = self.osmod.form_gui.window['cb_enable_hifi_input_sampling'].get()
        if use_hifi_rx == True:
          multi_block = scipy_signal.resample(multi_block, int(len(multi_block) * 1/6))


        """ reset the remainder """
        self.osmod.resetDecoder()

        try:
          self.osmod.decoder_callback(multi_block, frequency)
        except:
          self.debug.info_message("Exception in decodeProcessing: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ))


        SNR_db = self.osmod.mod_2fsk8psk.calculateSNR(multi_block, frequency)
        self.osmod.form_gui.window['text_snr_value_new'].update("SNR dB (est.): "f"{SNR_db:.3f}")



      if True:
        #self.osmod.modulation_object.writeFileWavSR("sampled_audio.wav", multi_block, self.osmod.getRxSampleRate())

        self.osmod.best_fragments = []
        self.osmod.best_fragments_pass_fail = []

        save_sampled_signal_checked = self.osmod.form_gui.window['cb_savesampledsignal'].get()
        if save_sampled_signal_checked:
          sampled_signal_name = self.osmod.form_gui.window['in_sampledsignalname'].get()
          self.osmod.modulation_object.writeFileWavSR(sampled_signal_name, multi_block, self.osmod.getRxSampleRate())

        multi_block = self.osmod.getInputGain() * 0.001 * multi_block * (2**15 - 1) / np.max(np.abs(multi_block)) 

        show_czt_frequencies = self.osmod.form_gui.window['cb_test_show_czt_frequencies'].get()
        if show_czt_frequencies:
          self.debug.info_message("TEST CODE show_czt_frequencies in processRxData ...")
          self.debug.info_message("FREQUENCY LO WITH RESOLVER: " + str(self.osmod.modulation_object.resolveFrequencyToNDP(multi_block, 1, self.osmod.getCenterFrequency() - (self.osmod.carrier_separation / 2), 1.5, 10, 0, 12, 1000, self.osmod.getTxSampleRate()) - self.osmod.getCenterFrequency()))
          self.debug.info_message("FREQUENCY HI WITH RESOLVER: " + str(self.osmod.modulation_object.resolveFrequencyToNDP(multi_block, 1, self.osmod.getCenterFrequency() + (self.osmod.carrier_separation / 2), 1.5, 10, 0, 12, 1000, self.osmod.getTxSampleRate()) - self.osmod.getCenterFrequency()))

        separation_override = self.osmod.getSliderCarrierSeparation()



        original_center_frequency = self.osmod.center_frequency

        sync_mode_checked   = self.osmod.form_gui.window['cb_enable_sync_rx_processing_timing'].get()
        beacon_mode_checked = self.osmod.form_gui.window['cb_enable_beacon_mode'].get()

        saved_multi_block = multi_block.copy()
        saved_frequency = self.osmod.center_frequency

        automatic_mode_detection = self.osmod.form_gui.window['cb_enable_automatic_mode_detection'].get()
        if automatic_mode_detection:
          if sync_mode_checked or beacon_mode_checked:
            self.debug.info_message("Beacon / Time Sync enabled")

            _, dict_signal_candidates = self.osmod.modulation_object.findDecodeCandidates(multi_block, original_center_frequency)

            for key, value in dict_signal_candidates.items():
              current_frequency = int(key)
              signal_start = int(value["signal_start"])
              signal_end = int(value["signal_end"])
              mode_name = value["mode_name"]
              ideal = value["ideal_siglen"]

              self.osmod.form_gui.window['slider_frequency'].update(value=current_frequency)
              self.osmod.center_frequency = current_frequency

              if ideal != 0:
                multi_block = self.osmod.modulation_object.setExactMsglen(saved_multi_block, signal_start, ideal)
              else:
                multi_block = saved_multi_block[signal_start:signal_end]

              decode_it(mode_name)

            self.osmod.form_gui.window['slider_frequency'].update(value=saved_frequency)
            self.osmod.center_frequency = saved_frequency
          else: # squelch... decode as currently selected mode

            multi_block, dict_signal_candidates = self.osmod.modulation_object.findDecodeCandidates(multi_block, original_center_frequency)
            #_, dict_signal_candidates = self.osmod.modulation_object.findDecodeCandidates(multi_block, original_center_frequency)

            self.osmod.modulation_object.writeFileWavSR("sampled_audio.wav", multi_block, self.osmod.getRxSampleRate())

            mode = self.osmod.form_gui.window['combo_main_modem_prod_modes'].get()

            for key, value in dict_signal_candidates.items():
              current_frequency = int(key)
              self.osmod.form_gui.window['slider_frequency'].update(value=current_frequency)
              self.osmod.center_frequency = current_frequency
              decode_it(mode)

            self.osmod.form_gui.window['slider_frequency'].update(value=saved_frequency)
            self.osmod.center_frequency = saved_frequency

        else:
          mode = self.osmod.form_gui.window['combo_main_modem_prod_modes'].get()
          decode_it(mode)


    except:
      sys.stdout.write("Exception in processRxData: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")


  def re_decode(self, window, values, form_gui):
    try:
      #lds_selector = int(values['combo_re_decode_selector'])
      #form_gui.osmod.override_resample_params = True
      #form_gui.osmod.lds_selector = lds_selector


      form_gui.window['cb_test_routine_use_audio_sample'].update(True)
      form_gui.window['combo_audio_sample_name'].update(value = 'sampled_audio.wav')
    
      test = form_gui.osmod.test  #OsmodTest(form_gui.osmod, window)
      #mode = values['combo_main_modem_modes']
      #noise = values['btn_slider_awgn']
      #text_num = values['combo_text_options'].split(':')[0]
      chunk_num = values['combo_chunk_options'].split(':')[0]
      amplitude = values['slider_amplitude']
      carrier_separation_override = values['slider_carrier_separation']

      #form_gui.osmod.writeModeToCache(mode, form_gui, values)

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

      test.values = values
      test.test_decode(audio_array, frequency, center_frequency, False, False, "", chunk_num, True)

      form_gui.window['cb_test_routine_use_audio_sample'].update(False)





      #auto_correct_lds = form_gui.window['cb_enable_block_level_resample_auto_correct'].get()
      #auto_correct_fs  = form_gui.window['cb_enable_auto_correct_frequency_only'].get()
      #if auto_correct_lds or auto_correct_fs:
      #  form_gui.window['combo_re_decode_selector'].update(value = str((lds_selector + 1) % 2 ))
      #form_gui.osmod.override_resample_params = False


    except:
      sys.stdout.write("Exception in re_decode: " + str(sys.exc_info()[0]) + str(sys.exc_info()[1] ) + "\n")

