# OSMOD v0.4.4 alpha

PSK/FSK modulation and phase extraction using Quantized Time-Scale Holograms

"During development and testing of the LB28 I3 modes that utilize pulse train standing waves, specifically the testing of fixed absolute phase recovery with extrapolation, it has become apparent that not only are these effective techniques for phase recovery, but that the signal produced by the interposed three phase signal generator is in fact a quantized time-scale hologram with some very useful properties. These include:

* increased resilience to phase noise
* characters in the message having the appearance of being locked together or entangled thus eliminating phase drift
* ability to take multiple samples from the hologram to further enhance noise resilience by averaging out the noise. 
"

v0.4.4 includes:-

* live modem for sending and receiving audio via speaker and mic (entangled phonons) and ham radio (entangled photons) via VOX
* Iterative Convergence Engine to solve for the main five non-linear parameter variables of LB28 modes
* Multi-Slice hologram decodes
* Segmented Viterbi FEC: segmented messages with Viterbi, CRC, Extrapolation and Multi-Slice Hologram Decodes + Combination Decodes.
* 200 bit per second 2 carrier narrow mode
* Holographic Frequency Multiplexing: Multiple 4 carrier narrow modes - up to 200 bits per second.
* QSO via squelch mode with automatic linear doppler shift and frequency correction.
* Time Sync and Beacon Messaging with automatic mode and frequency detection.
* Multi Frame Messages
* CRC Filter

please note...audio testing is more effective at minimal magnitues i.e. barely audible. latency in the audio processing callbacks (instream and ostream) can significantly impact signal and decodes. modem tested successfully on Apple M4 laptop using lowest audio speaker setting; input magnitudes in the range 2 to 4

Instructions for running program...

either:-

1) use pre-built .so shared object for apple mac or
2) edit compile.sh or compile_linux_x86.sh and update name of .so for your OS and CPU architecture then run it to generate the .so file

run osmod:- python3 ./osmod_gui.py

view the console debug info to check compiled code loads correctly

testing confirms successful run on Apple Mac Book. 

<img width="2536" height="2122" alt="image" src="https://github.com/user-attachments/assets/f32e4e6e-c852-4af7-b417-1170dc5a0856" />

<img width="2306" height="1320" alt="performance_data_6" src="https://github.com/user-attachments/assets/20bb1c86-ac5b-4566-8c7f-0cee78e0eb2f" />

<img width="2310" height="1314" alt="performance_data_9" src="https://github.com/user-attachments/assets/b88c3db7-aeeb-4119-8b0b-e154f462e348" />

