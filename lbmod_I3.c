
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <getopt.h>
#include <complex.h>

#include "lbmod.h"

/*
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
*/


#define INTRA_COMBINE_TYPE1  0
#define INTRA_COMBINE_TYPE2  1
#define INTRA_COMBINE_TYPE3  2
#define INTRA_COMBINE_TYPE4  3
#define INTRA_COMBINE_TYPE5  4
#define INTRA_COMBINE_TYPE6  5
#define INTRA_COMBINE_TYPE7  6
#define INTRA_COMBINE_TYPE8  7 
#define INTRA_COMBINE_TYPE9  8
#define INTRA_COMBINE_TYPE10 9


typedef int (*COMBINE_FUNCTION) (double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result ); 


typedef struct{
  char*  mode_name;
  int    symbol_block_size;
  int    symbols_per_block;
  int    pulses_per_block;
  int    sample_rate;
  int    num_carriers;
  int    carrier_separation;
  int    pulse_length;
  int    half_pulse;
  int    half_pulse_dws;
  int    half_no_signal;

  float  dws_skew[4];
  char*  baseband_conversion;
  float* fft_filter; 
  float* fft_intrpolate;
  float downconvert_shift;
  complex double* temp_pulse_buffer;
  complex double* temp_pulse_buffer_2;

} MODE;

MODE current_mode;

MODE getCurrentModeStruct()
{ 
  return current_mode;
}


int set_mode_params(int symbol_block_size, int pulses_per_block, int sample_rate, float downconvert_shift, float* dws_skew)
{
  current_mode.symbol_block_size = symbol_block_size;
  current_mode.pulses_per_block  = pulses_per_block;
  current_mode.sample_rate       = sample_rate;
  current_mode.downconvert_shift = downconvert_shift;
  current_mode.pulse_length      = current_mode.symbol_block_size / current_mode.pulses_per_block;

  current_mode.dws_skew[0] = dws_skew[0];
  current_mode.dws_skew[1] = dws_skew[1];
  current_mode.dws_skew[2] = dws_skew[2];
  current_mode.dws_skew[3] = dws_skew[3];

  complex double temp [current_mode.pulse_length];
  current_mode.temp_pulse_buffer = temp;
  complex double temp2 [current_mode.pulse_length];
  current_mode.temp_pulse_buffer_2 = temp2;

  current_mode.half_pulse     = (int) (current_mode.pulse_length * 0.5);
  current_mode.half_pulse_dws = (int) (dws_skew[0] * current_mode.half_pulse);
  current_mode.half_no_signal = (int) (current_mode.half_pulse - current_mode.half_pulse_dws);

}


int copyPulse(double complex* pulse_1, double complex* pulse_2)
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_2[i] = pulse_1[i];
}

int addPulse(double complex* pulse_1, double complex* pulse_2, double complex* pulse_result)
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_1[i] + pulse_2[i];
}

int addPulseReal(double complex* pulse_1, double complex* pulse_2, double complex* pulse_result)
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_1[i] + crealf(pulse_2[i]);
}

int addPulseImag(double complex* pulse_1, double complex* pulse_2, double complex* pulse_result)
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_1[i] + cimagf(pulse_2[i]);
}

int productRealImag(double complex* pulse_1, double complex* pulse_2, double complex* pulse_result)
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_1[i] + 1j * pulse_2[i];
}


int multiplyPulse(double complex* pulse_1, double complex* pulse_2, double complex* pulse_result)
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_1[i] * pulse_2[i];
}

int deriveProduct(double complex** complex_exponential, int low_hi_index, double complex* sig1, double complex* sig2, double complex* pulse_result)
{
  addPulse(sig1, sig2, pulse_result);
  multiplyPulse(complex_exponential[low_hi_index], pulse_result, pulse_result);

  return 0;
  //return self.filter_low_pass(sig1, frequency[low_hi_index] - 115)
}

int zeroPulse(double complex* pulse_1, int skew)
{
  for(int i = 0; i<current_mode.half_no_signal + skew; i++)
    pulse_1[i] = 0.0;

  for(int i = current_mode.pulse_length - current_mode.half_no_signal + skew; i<current_mode.pulse_length; i++)
    pulse_1[i] = 0.0;
}

int initializePulse(double complex* pulse_1)
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_1[i] = 0.0;
}

int deriveProduct_dws_skew(double complex** complex_exponential, int low_hi_index, double complex* sig1, double complex* sig2, double complex* pulse_result)
{
  int skew_1 = (int) (current_mode.dws_skew[1] * current_mode.half_no_signal);
  int skew_2 = (int) (current_mode.dws_skew[2] * current_mode.half_no_signal);
  int skew_3 = (int) (current_mode.dws_skew[3] * current_mode.half_no_signal);

  addPulse(sig1, sig2, current_mode.temp_pulse_buffer);

  copyPulse(current_mode.temp_pulse_buffer, current_mode.temp_pulse_buffer_2);
  zeroPulse(current_mode.temp_pulse_buffer_2, skew_1);
  copyPulse(current_mode.temp_pulse_buffer_2, pulse_result);

  copyPulse(current_mode.temp_pulse_buffer, current_mode.temp_pulse_buffer_2);
  zeroPulse(current_mode.temp_pulse_buffer_2, skew_2);
  addPulse(current_mode.temp_pulse_buffer_2, pulse_result, pulse_result);

  copyPulse(current_mode.temp_pulse_buffer, current_mode.temp_pulse_buffer_2);
  zeroPulse(current_mode.temp_pulse_buffer_2, skew_3);
  addPulse(current_mode.temp_pulse_buffer_2, pulse_result, pulse_result);

  multiplyPulse(complex_exponential[low_hi_index], pulse_result, pulse_result);

  return 0;
}

int downconvert_I3_RelExp(double complex * signal_lower, double complex * signal_higher, int signal_length, int* interpolated_lower, int* interpolated_higher, int interpolated_length, float* frequency, int pulse_start_index)
{
    int (*deriv_function) (double complex** complex_exponential, int low_hi_index, double complex* sig1, double complex* sig2, double complex* pulse_result);

    if ( current_mode.dws_skew[0] == 1.0 ) 
      deriv_function = deriveProduct;
    else
      //deriv_function = deriveProduct_dws_skew;
      deriv_function = deriveProduct;

    int center_delta = (int)(current_mode.downconvert_shift * current_mode.pulse_length);
    int index = 0;

    double time[current_mode.pulse_length]; 
    for(int i = 0; i < current_mode.pulse_length; i++)
      time[i] = (double)i / (double)current_mode.sample_rate;

    double complex complex_exponential_lower[current_mode.pulse_length]; 
    double complex complex_exponential_higher[current_mode.pulse_length]; 
    for(int i = 0; i < current_mode.pulse_length; i++) {
      complex_exponential_lower[i]  = cexp(-1j * 2 * M_PI * frequency[0] * time[i]);
      complex_exponential_higher[i] = cexp(-1j * 2 * M_PI * frequency[1] * time[i]);
    }

    complex double zero_pulse[current_mode.pulse_length]; 
    for(int i = 0; i < current_mode.pulse_length; i++)
      zero_pulse[i] = 0;

    double complex * complex_exponential[2] = {complex_exponential_lower, complex_exponential_higher};
    double complex buffer_array[ current_mode.pulses_per_block * current_mode.pulse_length ];
    int num_full_blocks = signal_length / current_mode.symbol_block_size;
    int useable_length = div(interpolated_length, 3).quot * 3;

    for(int block_count = 0; block_count < num_full_blocks ; block_count++)
    {
        int offset = (block_count * current_mode.pulses_per_block) * current_mode.pulse_length;

        /* lower */
        /* A, B, C, A, B, C*/
        for( int index_counter = 0; index_counter < useable_length; index_counter++) 
        {
          index = interpolated_lower[index_counter];
          copyPulse( &signal_lower[(index * current_mode.pulse_length) + center_delta + pulse_start_index + offset], &buffer_array[index * current_mode.pulse_length]);
        }

        for( int index_counter = 1; index_counter < useable_length; index_counter++) 
        {
          index = interpolated_lower[index_counter];
          deriv_function(complex_exponential, 0, &buffer_array[(index-1) * current_mode.pulse_length], &buffer_array[index * current_mode.pulse_length], &signal_lower[offset + pulse_start_index + (index * current_mode.pulse_length)] );
        }
        deriv_function(complex_exponential, 0, &buffer_array[(useable_length-1) * current_mode.pulse_length], &buffer_array[0], &signal_lower[offset + pulse_start_index] );

        //for( int index = useable_length; index < interpolated_length; index++) 
        //  copyPulse(zero_pulse, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset]);


        /* higher */
        for( int index_counter = 0; index_counter < useable_length; index_counter++) 
        {
          index = interpolated_higher[index_counter];
          copyPulse( &signal_higher[(index * current_mode.pulse_length) + center_delta + pulse_start_index + offset], &buffer_array[index * current_mode.pulse_length]);
        }

        for( int index_counter = 1; index_counter < useable_length; index_counter++) 
        {
          index = interpolated_higher[index_counter];
          deriv_function(complex_exponential, 1, &buffer_array[(index-1) * current_mode.pulse_length], &buffer_array[index * current_mode.pulse_length], &signal_higher[offset + pulse_start_index + (index * current_mode.pulse_length)] );
        }
        deriv_function(complex_exponential, 1, &buffer_array[(useable_length-1) * current_mode.pulse_length], &buffer_array[0], &signal_higher[offset + pulse_start_index] );

        //for( int index = useable_length; index < interpolated_length; index++) 
        //  copyPulse(zero_pulse, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset]);

    }

    return 0;
}


int combine_type_1(double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result )
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_a[i];
}

int combine_type_2(double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result )
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_a[i] + pulse_b[i];
}

int combine_type_3(double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result )
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_all[i] + (pulse_a[i] + pulse_b[i]);
}

int combine_type_4(double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result )
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_all[i] -  (pulse_a[i] + pulse_b[i]);
}

int combine_type_5(double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result )
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = (pulse_all[i] + (pulse_a[i] + pulse_b[i])) - pulse_c[i];
}

int combine_type_6(double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result )
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_max[i];
}

int combine_type_7(double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result )
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_product_1[i];
}

int combine_type_8(double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result )
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_product_2[i];
}

int combine_type_9(double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result )
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_product_3[i];
}

int combine_type_10(double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result )
{
  for(int i = 0; i<current_mode.pulse_length; i++)
    pulse_result[i] = pulse_all[i];
}


int combine_compare_type_1(int index, int div_param)
{
  return div(index, div_param).quot;
}

int combine_compare_type_2(int index, int div_param)
{
  return div(index, div_param).rem;
}

COMBINE_FUNCTION combine_func[10] = {combine_type_1, combine_type_2, combine_type_3, combine_type_4, combine_type_5, combine_type_6, combine_type_7, combine_type_8, combine_type_9, combine_type_10};

int receive_pre_filters_average_data_intra_triple(double complex * signal_lower, double complex * signal_higher, int combine_type, int signal_length, int* interpolated_lower, int* interpolated_higher, int interpolated_length, int pulse_start_index)
{
    int (*combine_function) (double complex* pulse_a, double complex* pulse_b, double complex* pulse_c, double complex* pulse_all, double complex* pulse_max, double complex* pulse_product_1, double complex* pulse_product_2, double complex* pulse_product_3, double complex* pulse_result ); 
    combine_function = combine_func[combine_type];

    int (*combine_compare_func) (int index, int div_param);
    combine_compare_func = combine_compare_type_1;
    //combine_compare_func = combine_compare_type_2;

    double complex lower_pulse_a[current_mode.pulse_length];
    double complex lower_pulse_b[current_mode.pulse_length];
    double complex lower_pulse_c[current_mode.pulse_length];
    double complex lower_pulse_all[current_mode.pulse_length];

    double complex higher_pulse_a[current_mode.pulse_length];
    double complex higher_pulse_b[current_mode.pulse_length];
    double complex higher_pulse_c[current_mode.pulse_length];
    double complex higher_pulse_all[current_mode.pulse_length];

    double complex lower_pulse_a_real[current_mode.pulse_length];
    double complex lower_pulse_b_real[current_mode.pulse_length];
    double complex lower_pulse_c_real[current_mode.pulse_length];
    double complex lower_pulse_a_imag[current_mode.pulse_length];
    double complex lower_pulse_b_imag[current_mode.pulse_length];
    double complex lower_pulse_c_imag[current_mode.pulse_length];
    double complex lower_pulse_all_real[current_mode.pulse_length];
    double complex lower_pulse_all_imag[current_mode.pulse_length];

    double complex higher_pulse_a_real[current_mode.pulse_length];
    double complex higher_pulse_b_real[current_mode.pulse_length];
    double complex higher_pulse_c_real[current_mode.pulse_length];
    double complex higher_pulse_a_imag[current_mode.pulse_length];
    double complex higher_pulse_b_imag[current_mode.pulse_length];
    double complex higher_pulse_c_imag[current_mode.pulse_length];
    double complex higher_pulse_all_real[current_mode.pulse_length];
    double complex higher_pulse_all_imag[current_mode.pulse_length];

    double complex * max_pulse_lower;
    double complex * product_pulse_lower1;
    double complex * product_pulse_lower2;
    double complex product_pulse_lower3[current_mode.pulse_length];

    double complex * max_pulse_higher;
    double complex * product_pulse_higher1;
    double complex * product_pulse_higher2;
    double complex product_pulse_higher3[current_mode.pulse_length];

    int index = 0;

    int num_full_blocks = signal_length / current_mode.symbol_block_size;
    int useable_length = div(interpolated_length, 3).quot * 3;

    for(int block_count = 0; block_count < num_full_blocks ; block_count++)
    {
        initializePulse(lower_pulse_a_real);
        initializePulse(lower_pulse_b_real);
        initializePulse(lower_pulse_c_real);
        initializePulse(lower_pulse_all_real);
        initializePulse(lower_pulse_a_imag);
        initializePulse(lower_pulse_b_imag);
        initializePulse(lower_pulse_c_imag);
        initializePulse(lower_pulse_all_imag);
 
        initializePulse(higher_pulse_a_real);
        initializePulse(higher_pulse_b_real);
        initializePulse(higher_pulse_c_real);
        initializePulse(higher_pulse_all_real);
        initializePulse(higher_pulse_a_imag);
        initializePulse(higher_pulse_b_imag);
        initializePulse(higher_pulse_c_imag);
        initializePulse(higher_pulse_all_imag);

        int offset = (block_count * current_mode.pulses_per_block) * current_mode.pulse_length;

        /* lower */
        for( int index_counter = 0; index_counter < useable_length; index_counter++) 
        {
          index = interpolated_lower[index_counter];
          if (div(index, 3).rem == 0)
          {
            addPulseReal( lower_pulse_a_real, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_a_real); 
            addPulseImag( lower_pulse_a_imag, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_a_imag); 

            addPulseReal( lower_pulse_all_real, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_all_real); 
            addPulseImag( lower_pulse_all_imag, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_all_imag); 
          }
          else if (div(index + 2, 3).rem == 0)
          {
            addPulseReal( lower_pulse_b_real, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_b_real); 
            addPulseImag( lower_pulse_b_imag, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_b_imag); 

            addPulseReal( lower_pulse_all_real, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_all_real); 
            addPulseImag( lower_pulse_all_imag, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_all_imag); 
          }
          else if (div(index + 1, 3).rem == 0)
          {
            addPulseReal( lower_pulse_c_real, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_c_real); 
            addPulseImag( lower_pulse_c_imag, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_c_imag); 

            addPulseReal( lower_pulse_all_real, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_all_real); 
            addPulseImag( lower_pulse_all_imag, &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset], lower_pulse_all_imag); 
          }

          index = interpolated_higher[index_counter];

          if (div(index, 3).rem == 0)
          {
            addPulseReal( higher_pulse_a_real, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_a_real); 
            addPulseImag( higher_pulse_a_imag, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_a_imag); 

            addPulseReal( higher_pulse_all_real, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_all_real); 
            addPulseImag( higher_pulse_all_imag, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_all_imag); 
          }
          else if (div(index + 2, 3).rem == 0)
          {
            addPulseReal( higher_pulse_b_real, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_b_real); 
            addPulseImag( higher_pulse_b_imag, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_b_imag); 

            addPulseReal( higher_pulse_all_real, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_all_real); 
            addPulseImag( higher_pulse_all_imag, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_all_imag); 
          }
          else if (div(index + 1, 3).rem == 0)
          {
            addPulseReal( higher_pulse_c_real, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_c_real); 
            addPulseImag( higher_pulse_c_imag, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_c_imag); 

            addPulseReal( higher_pulse_all_real, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_all_real); 
            addPulseImag( higher_pulse_all_imag, &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset], higher_pulse_all_imag); 
          }
        }

        productRealImag(lower_pulse_a_real, lower_pulse_a_imag, lower_pulse_a);
        productRealImag(lower_pulse_b_real, lower_pulse_b_imag, lower_pulse_b);
        productRealImag(lower_pulse_c_real, lower_pulse_c_imag, lower_pulse_c);
        productRealImag(lower_pulse_all_real, lower_pulse_all_imag, lower_pulse_all);

        productRealImag(higher_pulse_a_real, higher_pulse_a_imag, higher_pulse_a);
        productRealImag(higher_pulse_b_real, higher_pulse_b_imag, higher_pulse_b);
        productRealImag(higher_pulse_c_real, higher_pulse_c_imag, higher_pulse_c);
        productRealImag(higher_pulse_all_real, higher_pulse_all_imag, higher_pulse_all);

        max_pulse_lower      = lower_pulse_a;
        product_pulse_lower1 = lower_pulse_b;
        product_pulse_lower2 = lower_pulse_c;
        addPulse(lower_pulse_b, lower_pulse_c, product_pulse_lower3);

        max_pulse_higher      = higher_pulse_a;
        product_pulse_higher1 = higher_pulse_b;
        product_pulse_higher2 = higher_pulse_c;
        addPulse(higher_pulse_b, higher_pulse_c, product_pulse_higher3);

        int max_useable_lower = useable_length / 3;
        int max_useable_higher = useable_length / 3;

        for( int index_counter = 0; index_counter < useable_length; index_counter++) 
        {
          index = interpolated_lower[index_counter];

          if (combine_compare_func(index, max_useable_lower) == 0)
            combine_function(lower_pulse_a, lower_pulse_b, lower_pulse_c, lower_pulse_all, max_pulse_lower, product_pulse_lower1, product_pulse_lower2, product_pulse_lower3,  &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset]);
          else if (combine_compare_func(index, max_useable_lower) == 1)
            combine_function(lower_pulse_b, lower_pulse_c, lower_pulse_a, lower_pulse_all, max_pulse_lower, product_pulse_lower1, product_pulse_lower2, product_pulse_lower3,  &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset]);
          else if (combine_compare_func(index, max_useable_lower) == 2)
            combine_function(lower_pulse_c, lower_pulse_a, lower_pulse_b, lower_pulse_all, max_pulse_lower, product_pulse_lower1, product_pulse_lower2, product_pulse_lower3,  &signal_lower[(index * current_mode.pulse_length) + pulse_start_index + offset]);

          index = interpolated_higher[index_counter];

          if (combine_compare_func(index, max_useable_higher) == 0)
            combine_function(higher_pulse_a, higher_pulse_b, higher_pulse_c, higher_pulse_all, max_pulse_higher, product_pulse_higher1, product_pulse_higher2, product_pulse_higher3,  &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset]);
          else if (combine_compare_func(index, max_useable_higher) == 1)
            combine_function(higher_pulse_b, higher_pulse_c, higher_pulse_a, higher_pulse_all, max_pulse_higher, product_pulse_higher1, product_pulse_higher2, product_pulse_higher3,  &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset]);
          else if (combine_compare_func(index, max_useable_higher) == 2)
            combine_function(higher_pulse_c, higher_pulse_a, higher_pulse_b, higher_pulse_all, max_pulse_higher, product_pulse_higher1, product_pulse_higher2, product_pulse_higher3,  &signal_higher[(index * current_mode.pulse_length) + pulse_start_index + offset]);
        }
    }
}


int identifyPulseTrain3(double complex * signal, int signal_length, float list_factor, int * return_list)
{
    float sum_at_location[current_mode.pulses_per_block];

    int num_full_blocks = signal_length / current_mode.symbol_block_size;
    signal_length = num_full_blocks * current_mode.symbol_block_size;

    for( int pulse_num = 0; pulse_num < current_mode.pulses_per_block; pulse_num++) 
    {
      int location = (pulse_num * current_mode.pulse_length);
      sum_at_location[pulse_num] = 0.0;
      for( int signal_loop = location; signal_loop < signal_length; signal_loop += current_mode.symbol_block_size )
        sum_at_location[pulse_num] = sum_at_location[pulse_num] + cabs(signal[signal_loop]);
    }

    float max_all = 0.0;
    for( int counter = 0; counter < current_mode.pulses_per_block; counter ++)
      max_all = fmax(max_all, sum_at_location[counter]);

    int return_list_counter = 0;
    float threshold = max_all * list_factor;
    for( int counter = 0; counter < current_mode.pulses_per_block; counter ++)
    {
      if( sum_at_location[counter] >= threshold)
      {
        return_list[return_list_counter] = counter;
        return_list_counter = return_list_counter + 1;
      }
    }
    return return_list_counter;
}


int identifyStrongestPeaks(double complex * signal, int signal_length, int resolution_increment, int consolidation_amount, int specify_range, int* range_lohi, int * result_min_max)
{
    int range_lo = 0;
    int range_hi = current_mode.pulse_length;
    if( specify_range == 1)
    {
      range_lo = range_lohi[0];
      range_hi = range_lohi[1];
    }

    int num_points = (range_hi - range_lo) / resolution_increment;
    float sum_at_location[num_points];

    for( int location = range_lo; location < range_hi; location += resolution_increment )
    {
      int index = (location - range_lo) / resolution_increment;
      sum_at_location[index] = 0.0;
      for( int signal_loop = location; signal_loop < signal_length; signal_loop += current_mode.pulse_length )
        for( int consolidation_loop = 0; consolidation_loop < consolidation_amount; consolidation_loop++)
          sum_at_location[index] = sum_at_location[index] + cabs(signal[signal_loop + consolidation_loop]);
    }

    float max_all = sum_at_location[0];
    float min_all = sum_at_location[0];
    for( int counter = 1; counter < num_points; counter ++)
    {
      max_all = fmax(max_all, sum_at_location[counter]);
      min_all = fmin(min_all, sum_at_location[counter]);
    }

    int index_max = 0;
    int index_min = 0;
    for( int counter = 0; counter < num_points; counter ++)
    {
      if( sum_at_location[counter] >= max_all)
        index_max = range_lo + (counter * resolution_increment);
      else if( sum_at_location[counter] <= min_all)
        index_min = range_lo + (counter * resolution_increment);
    }
    result_min_max[0] = index_max;
    result_min_max[1] = index_min;

    return 0;
}
