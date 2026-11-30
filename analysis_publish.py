# <codecell>

import matplotlib.pyplot as P
import picai_eval.eval as pe
import numpy as np
import nibabel as nb
import os
from importlib import reload
from report_guided_annotation import extract_lesion_candidates
import scipy.stats as ss
import mplsty_mrm as mrm
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.gridspec import GridSpec
import matplotlib.gridspec as gridspec
import scipy.ndimage as ndi

voxel_vol=0.416667**2*1.5*1e-3 #volume in ml

if 'res_dict_boot' not in locals():
  res_dict_boot=None
  dice_result_dict=None

reload(pe)


def overlap(seg_small,seg_big):
    """Calculate overlap of seg_small with seg_big for N-D bool Arrays """
    epsilon = 1e-8
    ovl_num = np.sum(seg_small[seg_big == 1])
    ovl_denom = np.sum(seg_small)
    return float((ovl_num + epsilon) / (ovl_denom + epsilon))

def dice_coefficient(y_true, y_pred):
  intersection = np.sum(y_true * y_pred)
  return (2. * intersection) / (np.sum(y_true) + np.sum(y_pred))


def elc_vol(pred,idx):
  path_zonalseg=os.path.join('path_zonal',
                             '{:04d}.nii.gz'.format(int(idx)))
  if not os.path.exists(path_zonalseg):
    print('Error with path_zonalseg')
    return None
  zonal_seg=np.uint8(np.float32(nb.load(path_zonalseg).dataobj)).T
  zonal_seg_binary=zonal_seg>0
  res,conf,blobs=extract_lesion_candidates(pred)
  #remove all lesions that do not overlap
  #0 is background and threfore ignored
  num_lesion=len(np.unique(blobs))-1
  for l_id in range(1,num_lesion+1):
    olv=overlap(blobs==l_id,zonal_seg_binary)
    if olv<0.05:
      res[blobs==l_id]=0
  return res

def newcombe_diff_ci(k1, n1, k2, n2, confidence_level=0.95, cc=True):
  """
    Compute the Newcombe-Wilson hybrid confidence interval for p1 - p2.

    Parameters:
    k1, n1 : int - successes and trials in group 1
    k2, n2 : int - successes and trials in group 2
    confidence_level : float - e.g., 0.95 for a 95% CI
    cc : bool - if True, applies continuity correction (Newcombe Method 11)
    """
  method = "wilsoncc" if cc else "wilson"

  # 1. Compute individual Wilson score intervals via SciPy
  ci1 = ss.binomtest(k1, n1).proportion_ci(
      confidence_level=confidence_level, method=method
  )
  ci2 = ss.binomtest(k2, n2).proportion_ci(
      confidence_level=confidence_level, method=method
  )

  p1 = k1 / n1
  p2 = k2 / n2
  diff = p1 - p2

  # 2. Combine individual bounds using Newcombe's hybrid formula
  lower = diff - np.sqrt((p1 - ci1.low) ** 2 + (ci2.high - p2) ** 2)
  upper = diff + np.sqrt((ci1.high - p1) ** 2 + (p2 - ci2.low) ** 2)

  return diff, float(lower), float(upper)


def curved_band(
    ax,
    x0,
    x1,
    y0_bottom,
    y0_top,
    y1_bottom,
    y1_top,
    color,
    alpha=0.35,
    curvature=0.35,
):
    """
    Draw a filled curved band connecting one segment on the left
    stacked bar to one segment on the right stacked bar.

    Parameters
    ----------
    x0, x1
        Horizontal positions of the left and right ends of the band.

    y0_bottom, y0_top
        Vertical extent of the band on the left side.

    y1_bottom, y1_top
        Vertical extent of the band on the right side.

    curvature
        Controls how strongly the band bends.
        0.0 -> almost straight
        0.3 -> gentle curve
        0.5 -> strong Sankey-like curve

    Notes
    -----
    The band is created from two cubic Bezier curves:

        lower edge:
            left-bottom  -> right-bottom

        upper edge:
            right-top -> left-top

    These two curves plus the vertical edges form a closed shape
    that can be filled with a colour.

    The CURVE4 path code in Matplotlib represents a cubic Bezier
    segment defined by:

        start point
        control point 1
        control point 2
        end point

    We place the control points part-way between x0 and x1,
    which creates the smooth horizontal bend.
    """

    dx = x1 - x0

    # Distance of control points from the ends.
    # Larger values produce stronger curvature.
    c = dx * curvature

    verts = [
        # ---------------------------------------------------------
        # Lower edge of band
        # ---------------------------------------------------------
        (x0, y0_bottom),       # start point
        (x0 + c, y0_bottom),   # control point 1
        (x1 - c, y1_bottom),   # control point 2
        (x1, y1_bottom),       # end point

        # ---------------------------------------------------------
        # Right vertical edge
        # ---------------------------------------------------------
        (x1, y1_top),

        # ---------------------------------------------------------
        # Upper edge of band
        # (travelling back toward the left)
        # ---------------------------------------------------------
        (x1 - c, y1_top),      # control point 1
        (x0 + c, y0_top),      # control point 2
        (x0, y0_top),          # end point

        # CLOSEPOLY requires one extra vertex
        (x0, y0_bottom),
    ]

    codes = [
        Path.MOVETO,

        # Lower cubic Bezier
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,

        # Right edge
        Path.LINETO,

        # Upper cubic Bezier
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,

        # Close shape
        Path.CLOSEPOLY,
    ]

    patch = PathPatch(
        Path(verts, codes),
        facecolor=color,
        edgecolor='none',
        alpha=alpha,
    )

    ax.add_patch(patch)

# <codecell>
save_path_zssmnet='./save_npy/zssmnet_volex.npz'
print('zssmnet')
if not os.path.exists(save_path_zssmnet) or 1==2:
  metrics_zssmnet = pe.evaluate_folder(
    y_det_dir='./dataset/zssmnet',
    y_true_dir='./dataset/labelsTr',
    y_det_postprocess_func=elc_vol,
  )
  np.savez_compressed(save_path_zssmnet,metrics_zssmnet)
else:
  metrics_zssmnet = np.load(save_path_zssmnet,allow_pickle=True)['arr_0'][()]

save_path_rsnnunet='./save_npy/rsnnunet_volex.npz'
print('rsnnunet')
if not os.path.exists(save_path_rsnnunet) or 1==2:
  metrics_rsnnunet = pe.evaluate_folder(
    y_det_dir='./dataset/rsnnunet',
    y_true_dir='./dataset/labelsTr',
    y_det_postprocess_func=elc_vol,
  )
  np.savez_compressed(save_path_rsnnunet,metrics_rsnnunet)
else:
  metrics_rsnnunet = np.load(save_path_rsnnunet,allow_pickle=True)['arr_0'][()]

save_path_itunet='./save_npy/itunet_volex.npz'
print('itunet')
if not os.path.exists(save_path_itunet) or 1==2:
  metrics_itunet = pe.evaluate_folder(
    y_det_dir='./dataset/itunet',
    y_true_dir='./dataset/labelsTr',
    y_det_postprocess_func=elc_vol,
  )
  np.savez_compressed(save_path_itunet,metrics_itunet)
else:
  metrics_itunet = np.load(save_path_itunet,allow_pickle=True)['arr_0'][()]



  
print('Metrics Loading Finished')

metrics_dict={
  'zssmnet' : metrics_zssmnet,
  'itunet' : metrics_itunet,
  'rsnnunet' : metrics_rsnnunet,
}

name_dict={
  'zssmnet' : 'Z-SSMNet',
  'itunet' : 'ITUNet',
  'rsnnunet': 'nnU-Net',
}


pscore_marker={3:'o',4:'x',5:'d'}

if 1==1:
  # 0: patid; 1:Pca or not; 2: pirads score
  pirads_info_csv=np.genfromtxt('./Pirads_per_case.csv',
                                delimiter=',',skip_header=1,dtype=str)
  pirads_info={'{:04d}'.format(int(i[0])):str(i[1]) for i in pirads_info_csv}
  pat_info_dict={int(i): (int(metrics_zssmnet.case_target[i]),
                          int(pirads_info[i]))
                 for i in metrics_zssmnet.case_target}
  is_cancer=np.array([pat_info_dict[pat_idx][0] for pat_idx in pat_info_dict])
  pirads_list=np.array([pat_info_dict[pat_idx][1] for pat_idx in pat_info_dict])
  pirads_index_dict={
    pirads_score: [i for i in pat_info_dict if int(pat_info_dict[i][1])==pirads_score]
    for pirads_score in range(1,6)
  }

  all_pos=np.sum(is_cancer==1)
  all_neg=np.sum(is_cancer==0)
  index_true= (is_cancer==1)
  index_false= ~index_true
  
  threshold_dict={}
  for nn_model in metrics_dict:
    metrics_curr=metrics_dict[nn_model]
    sigcancer_mask=is_cancer
    pirads_mask=pirads_list
    all_pos=np.sum(sigcancer_mask==1)
    threshold_dict[nn_model]={}
    for pirads_score in [3,4,5]:
      sensitivity_radio=np.sum(pirads_mask[index_true]>=pirads_score)/all_pos
      ind_thres=np.searchsorted(metrics_curr.case_TPR,sensitivity_radio,side='left')
      threshold_curr=metrics_curr.thresholds_pat[ind_thres]
      threshold_dict[nn_model][pirads_score]=threshold_curr
  np.savez_compressed('save_npy/threshold_match_volexclude.npz',threshold_dict)


  
# <codecell>
if 1==1:
  #CI for primary pirads assessment
  #clopper pearson exact
  conv_int_dict={}
  for pirads_score in [3,4,5]:
    conv_int_dict[pirads_score]={}
    #sensitivity
    num_pred=np.sum(pirads_list[index_true]>=pirads_score)
    conv_int=ss.binomtest(num_pred, all_pos).proportion_ci(method='exact')
    conv_int_dict[pirads_score]['sensitivity']=[num_pred/all_pos,
                                                conv_int.low,conv_int.high]
    #specificity
    num_pred=np.sum(pirads_list[index_false]<pirads_score)
    conv_int=ss.binomtest(num_pred, all_neg).proportion_ci(method='exact')
    conv_int_dict[pirads_score]['specificity']=[num_pred/all_neg,
                                                conv_int.low,conv_int.high]
# <codecell>
if 1==2:
  """
  Fig 1.
  ROC, PrecisionRecall, FROC curves comparison
  """
  figsize=mrm.fig_size(1.,ratio=.33,format='portrait')
  fig=P.figure(figsize=figsize)
  sub_roc=fig.add_subplot(131)
  sub_pr=fig.add_subplot(132)
  sub_froc=fig.add_subplot(133)
  for nn_model in metrics_dict:
    metrics_curr=metrics_dict[nn_model]
    plt_tmp,=sub_roc.plot(metrics_curr.case_FPR,metrics_curr.case_TPR,
                 label='{} AUC={:.2f}'.format(name_dict[nn_model],metrics_curr.auroc))

  if 1==1:
    #radiologists
    for pirads_score in [3,4,5]:
      sub_roc.errorbar(1-conv_int_dict[pirads_score]['specificity'][0],
                       conv_int_dict[pirads_score]['sensitivity'][0],
                       xerr=[[conv_int_dict[pirads_score]['specificity'][2]-
                              conv_int_dict[pirads_score]['specificity'][0]],
                             [conv_int_dict[pirads_score]['specificity'][0]-
                              conv_int_dict[pirads_score]['specificity'][1]]],
                       yerr=[[conv_int_dict[pirads_score]['sensitivity'][0]-
                              conv_int_dict[pirads_score]['sensitivity'][1]],
                             [conv_int_dict[pirads_score]['sensitivity'][2]-
                              conv_int_dict[pirads_score]['sensitivity'][0]]],
                       label='Radiologist Pirads$\geq${:d}'.format(pirads_score),
                       marker=pscore_marker[pirads_score],
                       )

  sub_roc.set_xlabel('1-Specificity')
  sub_roc.set_ylabel('Sensitivity')
  sub_roc.legend()
  minor_ticks = np.linspace(0, 1, 11)
  sub_roc.set_xticks(minor_ticks, minor=True)
  sub_roc.set_yticks(minor_ticks, minor=True)
  sub_roc.grid(which='both',alpha=.5)

  for nn_model in metrics_dict:
    metrics_curr=metrics_dict[nn_model]
    metrics_curr.lesion_FPR     #to generate metrics.thresholds
    plt_tmp,=sub_pr.plot(metrics_curr.recall,metrics_curr.precision,
                label='{} AP={:.2f}'.format(name_dict[nn_model],metrics_curr.AP))
    #Pirads 3-5 thresholds
    if 1==2:
      for pscore in [3,4,5]:
        ind_thres=np.searchsorted(-metrics_curr.thresholds,-threshold_dict[nn_model][pscore],side='right')
        sub_pr.plot(metrics_curr.recall[::-1][ind_thres],metrics_curr.precision[::-1][ind_thres],
                    marker=pscore_marker[pscore],color=plt_tmp.get_color())
  
  sub_pr.set_xlabel('Recall')
  sub_pr.set_ylabel('Precision')
  sub_pr.legend(loc=(0.01,0.01),fontsize=6)
  minor_ticks = np.linspace(0, 1, 11)
  sub_pr.set_xticks(minor_ticks, minor=True)
  sub_pr.set_yticks(minor_ticks, minor=True)
  sub_pr.grid(which='both',alpha=.5)


  for nn_model in metrics_dict:
    metrics_curr=metrics_dict[nn_model]
    metrics_curr.lesion_FPR     #to generate metrics.thresholds
    plt_tmp,=sub_froc.plot(metrics_curr.lesion_FPR,metrics_curr.lesion_TPR,
                label='{}'.format(name_dict[nn_model]))
    #Pirads 3-5 thresholds
    if 1==2:
      for pscore in [3,4,5]:
        ind_thres=np.searchsorted(-metrics_curr.thresholds,-threshold_dict[nn_model][pscore],side='left')
        sub_froc.plot(metrics_curr.lesion_FPR[ind_thres],metrics_curr.lesion_TPR[ind_thres],
                    marker=pscore_marker[pscore],color=plt_tmp.get_color())
        
  sub_froc.set_xlabel('False Positives per Case')
  sub_froc.set_ylabel('Lesion-level Sensitivity/Recall')
  sub_froc.set_xscale('log')
  sub_froc.set_xlim(1e-3,10.)
  sub_froc.set_ylim(0,1)
  sub_froc.legend()
  minor_ticks = np.linspace(0, 1, 11)
  sub_froc.set_yticks(minor_ticks, minor=True)
  sub_froc.grid(which='both',alpha=.5)

  #fig.tight_layout()
  fig.subplots_adjust(right=.98,top=.92,left=.06,bottom=.15,wspace=.3)
  fig.savefig('Plot/result_volexlude.pdf')
  fig.savefig('Plot/result_volexclude.png',dpi=300)
  fig.savefig('Plot/result_volexclude.svg',dpi=300)
  fig.savefig('Plot/result_volexclude.eps',dpi=300)

  #fig.show()

# <codecell>
if 1==2:
  """
  Fig S1
  ROC curves with confidence interval
  and p value for difference to nnunet
  """
  import scitool.extern.roc_comparison.compare_auc_delong_xu as cx
      
  nn_list=['zssmnet','itunet','rsnnunet']
  #nn_list=['zssmnet']
  figsize=mrm.fig_size(1.,ratio=.66,format='portrait')
  fig=P.figure(figsize=figsize)

  for i_m,nn_model in enumerate(nn_list):
    sub_curr_sens=fig.add_subplot(2,3,i_m+1)
    sub_curr_spec=fig.add_subplot(2,3,i_m+4)
    sub_curr_sens.set_title(name_dict[nn_model])
    metrics_curr=metrics_dict[nn_model]
    #sub_pr=fig.add_subplot(132)
    #sub_froc=fig.add_subplot(133)
    conf95=1.959963984540054
    target=np.array([metrics_curr.case_target[pat_id]
                     for pat_id in metrics_curr.case_target])
    pred=np.array([metrics_curr.case_pred[pat_id]
                   for pat_id in metrics_curr.case_pred])
    
    #Confidence interval AUC
    std_auc=conf95*np.sqrt(cx.delong_roc_variance(target,pred)[1])
    label="AUC {:.2f} ({:.2f} - {:.2f})".format(metrics_curr.auroc,
                                                   metrics_curr.auroc-std_auc,
                                                   metrics_curr.auroc+std_auc)
    if nn_model in ['zssmnet','itunet','rsnnunet_resenc']:
      pred_rsnnunet=np.array([metrics_rsnnunet.case_pred[pat_id]
                            for pat_id in metrics_rsnnunet.case_pred])
      target_rsnnunet=np.array([metrics_rsnnunet.case_target[pat_id]
                              for pat_id in metrics_rsnnunet.case_target])
      assert(np.allclose(target_rsnnunet,target))
      pval=cx.delong_roc_test(target, pred, pred_rsnnunet)[0,0]
      print(nn_model)
      print('log10 p value {:.1f}'.format(pval))
      print('p value {:.5f}'.format(10**pval))
        
    #Confidence interval for ROC curve sensitivity
    #rational: binomial distribution
    #given n predictions for m total targets what is the 95% interval
    #for the true detection probability for infinite amount of cases 
    index_true= np.nonzero(target)
    sum_true=np.sum(target)
    index_false= np.nonzero(1-target)
    sum_false=np.sum(1-target)
    
    conv_int_arr_sens=np.empty((len(metrics_curr.thresholds_pat),2))
    conv_int_arr_spec=np.empty((len(metrics_curr.thresholds_pat),2))
    for i,threshold in enumerate(metrics_curr.thresholds_pat):
      num_pred=np.sum(pred[index_true]>=threshold)
      conv_int=ss.binomtest(num_pred, sum_true).proportion_ci(method='exact')
      conv_int_arr_sens[i]=[conv_int.low,conv_int.high]
      
      num_pred=np.sum(pred[index_false]<threshold)
      conv_int=ss.binomtest(num_pred, sum_false).proportion_ci(method='exact')
      conv_int_arr_spec[i]=[conv_int.low,conv_int.high]


    sub_curr_sens.plot(metrics_curr.case_FPR,metrics_curr.case_TPR,
                     label=label)
    sub_curr_sens.fill_between( metrics_curr.case_FPR,
                           conv_int_arr_sens[:,0],conv_int_arr_sens[:,1], color='b', alpha=.15,
                           ec='None')
    sub_curr_sens.set_xlabel('1-Specificity')
    sub_curr_sens.set_ylabel('Sensitivity')
    sub_curr_sens.legend()
    #minor_ticks = np.linspace(0, 1, 11)
    #sub_curr_sens.set_xticks(minor_ticks, minor=True)
    #sub_curr_sens.set_yticks(minor_ticks, minor=True)
    sub_curr_sens.grid(which='both',alpha=.5)

    sub_curr_spec.plot(metrics_curr.case_FPR,metrics_curr.case_TPR,
                       label=label)
    sub_curr_spec.fill_betweenx( metrics_curr.case_TPR,
                                1-conv_int_arr_spec[:,1],1-conv_int_arr_spec[:,0], color='b', alpha=.15,
                                ec='None')
    sub_curr_spec.set_xlabel('1-Specificity')
    sub_curr_spec.set_ylabel('Sensitivity')
    #minor_ticks = np.linspace(0, 1, 11)
    #sub_curr_spec.set_xticks(minor_ticks, minor=True)
    #sub_curr_spec.set_yticks(minor_ticks, minor=True)
    sub_curr_spec.grid(which='both',alpha=.5)


  fig.tight_layout()
  fig.savefig('Plot/ROC_conf_volex.pdf')
  fig.savefig('Plot/ROC_conf_volex.png',dpi=300)
  fig.savefig('Plot/ROC_conf_volex.svg',dpi=300)

  #fig.show()

# <codecell>
create_docx=True
#create_docx=False
nn_list=['zssmnet','itunet','rsnnunet']
#nn_list=['zssmnet']
if 1==2:
  if not res_dict_boot or 1==1:
    """
    Table 2
    Specificity for matching sensitivity
    Result table (create_docx)
    and table_lesion
    """
    fig=P.figure(figsize=(15,4))
    res_dict_diff={}
    for i_m,nn_model in enumerate(nn_list):
      print(nn_model)
      print('---------------')
      metrics_curr=metrics_dict[nn_model]
      N_cases=metrics_curr.num_cases
      #remove cases that were excluded by the AI
      sigcancer_mask=is_cancer
      pirads_mask=pirads_list
      all_pos=np.sum(sigcancer_mask==1)
      all_neg=np.sum(sigcancer_mask==0)
      index_true= (sigcancer_mask==1)
      index_false= ~index_true
      pred=np.array([metrics_curr.case_pred[pat_id]
                     for pat_id in metrics_curr.case_pred])
      res_dict_diff[nn_model]={}
      for pirads_score in [3,4,5]:
      #for pirads_score in [5]:
        print('Pirads Score {}'.format(pirads_score))
        sensitivity_radio=conv_int_dict[pirads_score]['sensitivity'][0]
        specificity_radio=conv_int_dict[pirads_score]['specificity'][0]
        num_truepos_radio=np.sum(pirads_mask[index_true]>=pirads_score)
        num_trueneg_radio=np.sum(pirads_mask[index_false]<pirads_score)
        print('Sensitivity Radio {:.2f}'.format(sensitivity_radio))
        #find threshold for AI score to match sensitivity
        ind_thres=np.searchsorted(metrics_curr.case_TPR,sensitivity_radio,side='left')
        threshold_curr=metrics_curr.thresholds_pat[ind_thres]
        print('Threshold {:.4f}'.format(threshold_curr))
        threshold_dict[nn_model][pirads_score]=threshold_curr
        pred_thres=pred>=threshold_curr
        #sens_ai should be same or very close to sens radiologists
        num_truepos_ai=np.sum(pred_thres[index_true])
        sens_ai=num_truepos_ai/all_pos
        num_trueneg_ai=np.sum(~pred_thres[index_false])
        spec_ai=num_trueneg_ai/all_neg
        print('Sensitivity {} {:.2f}'.format(nn_model,sens_ai))
        print('Specificity {} {:.2f}'.format(nn_model,spec_ai))
        res_curr={}
        res_dict_boot[nn_model][pirads_score]=res_curr
        conv_int=ss.binomtest(num_truepos_ai, all_pos).proportion_ci(method='exact')
        res_curr['sensitivity_ai']=[sens_ai,conv_int.low,conv_int.high]
        conv_int=ss.binomtest(num_trueneg_ai, all_neg).proportion_ci(method='exact')
        res_curr['specificity_ai']=[spec_ai,conv_int.low,conv_int.high]
        conv_int=ss.binomtest(num_pred, all_neg).proportion_ci(method='exact')
        res_curr['sensitivity_radio']=conv_int_dict[pirads_score]['sensitivity']
        res_curr['specificity_radio']=conv_int_dict[pirads_score]['specificity']

        res_curr['diff_specificity']=newcombe_diff_ci(num_trueneg_radio,all_neg,num_trueneg_ai,all_neg)
        print('Rad  {:.4f}({:.4f}-{:.4f})\n'
              'AI {:.4f} ({:.4f}-{:.4f})\n'
              'Diff {:.4f} ({:.4f}-{:.4f})'.format(
                *res_curr['specificity_radio'],
                *res_curr['specificity_ai'],
                *res_curr['diff_specificity']
              ))
  if create_docx:
    from docx import Document

    document = Document()
    #this code creates a table with 2 rows and 2 columens 
    table = document.add_table(rows = 4 , cols = 9)
    #adding headers rows 
    top_row = table.rows[0].cells
    top_row[0].text = 'Primary assessment'     
    top_row[1].text = 'Sensitivity'
    top_row[2].text = 'Specificity Radiologist(CI)'

    for i_nn,nn_model in enumerate(nn_list):
      top_row[2*i_nn+3].text='Specificity {} (CI)'.format(name_dict[nn_model])
      top_row[2*i_nn+4].text='Specificity Radiologist-{} (CI)'.format(name_dict[nn_model])
      for i_ps,pirads_score in enumerate(res_dict_boot[nn_model]):
        #add radiologists
        res_curr=res_dict_boot[nn_model][pirads_score]
        if i_nn==0:
          table.rows[i_ps+1].cells[0].text='PI-RADS {}'.format(pirads_score)
          table.rows[i_ps+1].cells[1].text='{:.2f}'.format(res_curr['sensitivity_radio'][0])
          table.rows[i_ps+1].cells[2].text='{:.2f} ({:.2f}-{:.2f})'.format(
            *res_curr['specificity_radio'])
        table.rows[i_ps+1].cells[3+2*i_nn].text='{:.2f} ({:.2f}-{:.2f})'.format(
          *res_curr['specificity_ai'])
        table.rows[i_ps+1].cells[4+2*i_nn].text='{:.2f} ({:.2f}-{:.2f})'.format(
          *res_curr['diff_specificity'],)

    document.save('ComparisonRadioAI_volex.docx')

      
# <codecell>
"""
rule in rule out
Table 3
"""
case_dict={}

case_dict['case_100']={
  'sensitivity_ruleout': 1.,
  'specificity_rulein': 1.,
}

case_dict['case_spec98']={
  'sensitivity_ruleout': 1.,
  'specificity_rulein': 0.98,
}

case_list=[
  'case_spec98',
  #'case_100',

]



nn_list=[
  'zssmnet','itunet','rsnnunet'
         ]
#nn_list=nn_list[:1]
if 1==2:
    """
    rule in rule out
    """
    #nn_list=['rsnnunet']
    context={}

    for case_curr in case_list:
      sensitivity_ruleout=case_dict[case_curr]['sensitivity_ruleout']
      context['sens']='{:.2f}'.format(sensitivity_ruleout)
      specificity_rulein=case_dict[case_curr]['specificity_rulein']
      context['spec']='{:.2f}'.format(specificity_rulein)
      res_dict_boot={}
      print('')
      print('Rule in - Rule out')
      print('Sensitivity Ruleout: {}%'.format(sensitivity_ruleout*100))
      print('Specificity Rulein: {}%'.format(specificity_rulein*100))
      case_string='c1'

      figsize=mrm.fig_size(.5,ratio=1.,format='portrait')
      fig=P.figure(figsize=figsize)
      sub_roc=fig.add_subplot(111)

      for i_m,nn_model in enumerate(nn_list):
        print(nn_model)
        print('---------------')
        metrics_curr=metrics_dict[nn_model]
        N_cases=metrics_curr.num_cases
        sigcancer_mask=is_cancer
        all_pos=np.sum(sigcancer_mask==1)
        all_neg=np.sum(sigcancer_mask==0)
        index_true= (sigcancer_mask==1)
        index_false= ~index_true
        pred=np.array([metrics_curr.case_pred[pat_id]
                       for pat_id in metrics_curr.case_pred])
        pat_id_arr=np.array([pat_id for pat_id in metrics_curr.case_pred])
        #nn_score_boot=pred[boot_index]
        #find threshold for AI score to match sensitivity
        ind_thres_ruleout=np.searchsorted(metrics_curr.case_TPR,sensitivity_ruleout,side='left')
        threshold_ruleout=metrics_curr.thresholds_pat[ind_thres_ruleout]
        pred_thres_ruleout=pred<threshold_ruleout
        ruleout_pos=np.sum(pred_thres_ruleout[index_true])
        ruleout_neg=np.sum(pred_thres_ruleout[index_false])

        key_entry=nn_model[0]+'pro'+case_string
        context[key_entry]='{}/{} ({:.1f})'.format(ruleout_pos,all_pos,ruleout_pos/all_pos*100)
        key_entry=nn_model[0]+'nro'+case_string
        context[key_entry]='{}/{} ({:.1f})'.format(ruleout_neg,all_neg,ruleout_neg/all_neg*100)
        key_entry=nn_model[0]+'tro'+case_string
        context[key_entry]='{}/{} ({:.1f})'.format(ruleout_neg+ruleout_pos,N_cases,
                                                    (ruleout_neg+ruleout_pos)/N_cases*100)

        print('Rule out')
        print('Ruling out {:.1f}% neg ({}/{}) and {:.2f}% pos ({}/{}) '.format(
          ruleout_neg/all_neg*100,ruleout_neg,all_neg,
          ruleout_pos/all_pos*100,ruleout_pos,all_pos))
        print('Pos rule out ids: {}'.format(', '.join(pat_id_arr[pred_thres_ruleout & index_true])))
        #print('Threshold {:.4f}'.format(threshold_ruleout))

        ind_thres_rulein=np.searchsorted(metrics_curr.case_FPR,(1-specificity_rulein),side='right')
        threshold_rulein=metrics_curr.thresholds_pat[ind_thres_rulein]
        pred_thres_rulein=pred>threshold_rulein
        rulein_pos=np.sum(pred_thres_rulein[index_true])
        rulein_neg=np.sum(pred_thres_rulein[index_false])

        print('rule_out',threshold_ruleout,'rule_in',threshold_rulein)
        assert(threshold_ruleout<threshold_rulein)

        print('Rule in')
        print('Ruling in {:.1f}% pos ({}/{}) and {:.2f}% neg ({}/{})'.format(
          rulein_pos/all_pos*100,rulein_pos,all_pos,
          rulein_neg/all_neg*100,rulein_neg,all_neg))
        print('Neg rule in ids: {}'.format(', '.join(pat_id_arr[pred_thres_rulein & index_false])))

        key_entry=nn_model[0]+'pri'+case_string
        context[key_entry]='{}/{} ({:.1f})'.format(rulein_pos,all_pos,rulein_pos/all_pos*100,)
        key_entry=nn_model[0]+'nri'+case_string
        context[key_entry]='{}/{} ({:.1f})'.format(rulein_neg,all_neg,rulein_neg/all_neg*100,)
        key_entry=nn_model[0]+'tri'+case_string
        context[key_entry]='{}/{} ({:.1f})'.format(rulein_neg+rulein_pos,N_cases,
                                                   (rulein_neg+rulein_pos)/N_cases*100)

        left_pos=np.sum(~(pred_thres_rulein | pred_thres_ruleout)[index_true])
        left_neg=np.sum(~(pred_thres_rulein | pred_thres_ruleout)[index_false])

        key_entry=nn_model[0]+'pl'+case_string
        context[key_entry]='{}/{} ({:.1f})'.format(left_pos,all_pos,left_pos/all_pos*100)
        key_entry=nn_model[0]+'nl'+case_string
        context[key_entry]='{}/{} ({:.1f})'.format(left_neg,all_neg,left_neg/all_neg*100)
        key_entry=nn_model[0]+'tl'+case_string
        context[key_entry]='{}/{} ({:.1f})'.format(left_neg+left_pos,N_cases,
                                                   (left_neg+left_pos)/N_cases*100)

        print('Cases left')
        print('Cases_left {:.1f}% pos ({}/{}) and {:.2f}% neg ({}/{})'.format(
          left_pos/all_pos*100,left_pos,all_pos,
          left_neg/all_neg*100,left_neg,all_neg))
        print('Cases left total: {:.1f}% ({}/{})'.format(
          (left_pos+left_neg)/(all_pos+all_neg)*100,left_pos+left_neg,all_pos+all_neg))
        print('')
        if 1==1:
          """
          analysis of combined pathway approach 
          """
          cases_left=pat_id_arr[~pred_thres_rulein &  ~pred_thres_ruleout]
          #all cases with pirads >2 are MR positive
          pos_pirads=pirads_list>2
          pat_id_pospirads_left=pat_id_arr[pos_pirads & ~pred_thres_rulein &  index_true]
          pat_id_negpirads_left=pat_id_arr [~pos_pirads & index_false &  ~pred_thres_ruleout]
          pos_pirad_left=np.sum(pos_pirads[~pred_thres_rulein &  index_true])
          neg_pirad_left=np.sum(~pos_pirads[index_false &  ~pred_thres_ruleout])
          sens=(rulein_pos+pos_pirad_left)/all_pos
          spec=(ruleout_neg+neg_pirad_left)/all_neg

          #sensitivity
          conv_int_sens=ss.binomtest(rulein_pos+pos_pirad_left, all_pos).proportion_ci(method='exact')
          #specificity
          conv_int_spec=ss.binomtest(ruleout_neg+neg_pirad_left, all_neg).proportion_ci(method='exact')
          
          print(pos_pirad_left,neg_pirad_left)
          print('Sensitivity: {:.2f}% ({:.2f}%-{:.2f}%)'.format(sens*100,*(conv_int_sens*100)))
          print('Specificity: {:.2f}% ({:.2f}%-{:.2f}%)'.format(spec*100,*(conv_int_spec*100)))
          #print('Cases left: {}'.format(cases_left))

          plt_tmp,=sub_roc.plot(metrics_curr.case_FPR,metrics_curr.case_TPR,
                                label='{} AUC={:.3f}'.format(name_dict[nn_model],metrics_curr.auroc))
          sub_roc.errorbar(1-spec,sens,xerr=[[conv_int_spec[1]-spec],[spec-conv_int_spec[0]]],
                           yerr=[[sens-conv_int_sens[0]],[conv_int_sens[1]-sens]],
                           marker='d',color=plt_tmp.get_color())

          sub_roc.set_xlabel('1-specificity')
          sub_roc.set_ylabel('sensitivity')
          sub_roc.legend()
          minor_ticks = np.linspace(0, 1, 11)
          sub_roc.set_xticks(minor_ticks, minor=True)
          sub_roc.set_yticks(minor_ticks, minor=True)
          sub_roc.grid(which='both',alpha=.5)

      if 1==1:
        #radiologists
        for pirads_score in [3,4,5]:
          sub_roc.errorbar(1-conv_int_dict[pirads_score]['specificity'][0],
                           conv_int_dict[pirads_score]['sensitivity'][0],
                           xerr=[[conv_int_dict[pirads_score]['specificity'][2]-
                                  conv_int_dict[pirads_score]['specificity'][0]],
                                 [conv_int_dict[pirads_score]['specificity'][0]-
                                  conv_int_dict[pirads_score]['specificity'][1]]],
                           yerr=[[conv_int_dict[pirads_score]['sensitivity'][0]-
                                      conv_int_dict[pirads_score]['sensitivity'][1]],
                                 [conv_int_dict[pirads_score]['sensitivity'][2]-
                                      conv_int_dict[pirads_score]['sensitivity'][0]]],
                           label='Radiologist Pirads$\geq${:d}'.format(pirads_score),
                           marker=pscore_marker[pirads_score],
                           )
      fig.savefig('Plot/ROC_hybrid_{}.pdf'.format(case_curr))
      fig.savefig('Plot/ROC_hybrid_{}.svg'.format(case_curr))
      #Generate document
      #from pathlib import Path
      from docxtpl import DocxTemplate

      TEMPLATE = "./Docx_table/template_rulein_ruleout_single.docx"
      OUTPUT = "./Docx_table/output_{}.docx".format(case_curr)
      OUTPDF = "./Docx_table"

      doc = DocxTemplate(TEMPLATE)
      doc.render(context)
      doc.save(OUTPUT)
      print(f"Created: {OUTPUT}")
      os.system("soffice --headless --convert-to pdf --outdir {} {}".format(OUTPDF,OUTPUT))


# <codecell>
if 1==2:
  """
  Dice plot
  Fig S2
  """
  
  list_model=[
    'zssmnet',
    'itunet',
    'rsnnunet',
  ]

  make_plot=True
  #make_plot=False
  rerun_dice=True
  #rerun_dice=False

  #pirads_score=5
  voxel_vol=0.416667**2*1.5*1e-3 #volume in ml
  base_path='./'

  with_cancer=[i for i in pat_info_dict if pat_info_dict[i][0]==1 ]
  plt_dict={}

  if not dice_result_dict or rerun_dice:
    dice_result_dict={}
    for pat_idx in with_cancer[:]:
      print(pat_idx)
      pat_info=pat_info_dict[pat_idx]
      fn_reflabel='{:04d}.nii.gz'.format(pat_idx)
      #float32 first to make 0.99999998... to 1.0
      reflabel_arr=np.uint8(np.float32(
      nb.load(os.path.join('./dataset/labelsTr',fn_reflabel)).dataobj)).T
      assert(np.max(reflabel_arr)<2)
      #number of tumors in reflable
      lab_ref_arr, num_lesion_ref = ndi.label(reflabel_arr,structure = np.ones((3, 3, 3)))
      for i_m,model in enumerate(list_model[:]):
        if model not in dice_result_dict:
          dice_result_dict[model]={}
        #print(model)
        plt_dict[model]={}
        fn_detmap='{:04d}.npz'.format(pat_idx)
        detmap_path=os.path.join('./anno_map_volex',model,fn_detmap)
        if os.path.exists(detmap_path):
          detmap_arr=np.load(detmap_path)['arr_0']
        else:
          print('Warning: Score map does not exist: {}'.format(detmap_path))
          continue
        #number of tumors in detection map
        lab_detmap_arr, num_lesion_detmap = ndi.label(detmap_arr,
                                                      structure = np.ones((3, 3, 3)))
        for lesion_idx in range(num_lesion_ref):
          slice_lesion=np.argmax(np.sum(lab_ref_arr==(lesion_idx+1),axis=(1,2)))
          ref_label_lesion=(lab_ref_arr==(lesion_idx+1))
          lesion_vol=np.sum(ref_label_lesion)*voxel_vol
          #calculate dice score
          dice_lesion=0
          idx_det_lesion=-1
          for i in range(num_lesion_detmap):
            detmap_label_lesion=(lab_detmap_arr==(i+1))
            dice_detmap_lesion=dice_coefficient(ref_label_lesion,detmap_label_lesion)
            if dice_detmap_lesion>dice_lesion:
              dice_lesion=dice_detmap_lesion
              idx_det_lesion=i
          #print(lesion_idx,dice_lesion)
          #print('---------------------------------')
          dice_result_dict[model]['{}_{}'.format(pat_idx,lesion_idx)]=dice_lesion
  if 1==1:
    figsize=mrm.fig_size(1.,ratio=.33,format='portrait')
    fig=P.figure(figsize=figsize)
    sub=fig.add_subplot(111)
    if 1==1:
      for i_m,model in enumerate(dice_result_dict):
        if i_m==0:
          x_plot=np.arange(0,len(dice_result_dict[model]))
          #sub.set_xticks(x_plot,list(dice_result_dict[model].keys()),rotation=90)
          
          tick_list=['{}'.format(i) for i in x_plot+1]
          #asterics for lesion of same patient
          pat_tick_list=list(dice_result_dict[model].keys())
          for i_tick,tick in enumerate(tick_list):
            if pat_tick_list[i_tick].split('_')[0] in ['17','35']:
              tick_list[i_tick]='{}*'.format(tick)
          sub.set_xticks(x_plot,tick_list)
        dice_arr=np.array([dice_result_dict[model][tid] for tid in dice_result_dict[model]])
        plt_tmp,=sub.plot(x_plot,dice_arr,markersize=5,
                          marker=list(['o','d','x'])[i_m],ls='none',
                          label=name_dict[model.lower()])
        sub.axhline(np.median(dice_arr),ls='--',color=plt_tmp.get_color())

        q75, q25 = np.percentile(dice_arr, [75 ,25])
        iqr = q75 - q25
        print(model)
        print('Median {:.2f} ({:.2f}-{:.2f}) IQR: {:.2f}'.format(np.median(dice_arr),q25,q75,iqr))
    else:
      sub.plot(np.linspace(0,1))
    sub.legend()
    sub.grid()
    sub.set_ylabel('Dice Score')
    sub.set_xlabel('Lesion id')
    sub.set_ylim(-.05,1.05)
    sub.set_xlim(-1,41)
    fig.subplots_adjust(right=.99,top=.99,left=.06,bottom=.2)
    #fig.show()
    #fig.tight_layout()
    fig.savefig('Plot/dice_score.pdf')
    fig.savefig('Plot/dice_score.svg',dpi=300)
    
# <codecell>

"""
Fig. 2
rule in rule out
Alluvial style graphs
"""

if 1==2:
  case_dict={}

  case_dict['case_100']={
    'sensitivity_ruleout': 1.,
    'specificity_rulein': 1.,
  }

  case_dict['case_spec98']={
    'sensitivity_ruleout': 1.,
    'specificity_rulein': 0.98,
  }

  case_list=[
    'case_100',
    'case_spec98'
  ]


  nn_list=['zssmnet','itunet','rsnnunet']
  #nn_list=nn_list[:1]

  left_labels = ["Negative","Positive"]
  right_labels = ["Rule-out", "Radiologist\nAssessment", "Rule-in"]

  colors_left = ["tab:green","tab:red"]
  colors_right = ["tab:blue", "tab:orange", "tab:purple"]

  #nn_list=['nnunet']

  
  for i_c,case_curr in enumerate(case_list):
    
    figsize=mrm.fig_size(.6,ratio=2.5,format='portrait')
    fig = P.figure(figsize=figsize)

    num_col=1
    num_row=len(nn_list)
    gs = GridSpec(num_row,num_col, figure=fig,wspace=.4,
                    left=.15, bottom=.05, right=.88, top=.88)

    sensitivity_ruleout=case_dict[case_curr]['sensitivity_ruleout']
    specificity_rulein=case_dict[case_curr]['specificity_rulein']
    res_dict_boot={}
    print('')
    print('Rule-in - Rule-out')
    print('Sensitivity Ruleout: {}%'.format(sensitivity_ruleout*100))
    print('Specificity Rulein: {}%'.format(specificity_rulein*100))

    for i_m,nn_model in enumerate(nn_list):
      print(nn_model)
      print('---------------')
      metrics_curr=metrics_dict[nn_model]
      N_cases=metrics_curr.num_cases
      sigcancer_mask=is_cancer
      all_pos=np.sum(sigcancer_mask==1)
      all_neg=np.sum(sigcancer_mask==0)
      index_true= (sigcancer_mask==1)
      index_false= ~index_true
      pred=np.array([metrics_curr.case_pred[pat_id]
                     for pat_id in metrics_curr.case_pred])
      pat_id_arr=np.array([pat_id for pat_id in metrics_curr.case_pred])
      #nn_score_boot=pred[boot_index]
      #find threshold for AI score to match sensitivity
      ind_thres_ruleout=np.searchsorted(metrics_curr.case_TPR,sensitivity_ruleout,side='left')
      threshold_ruleout=metrics_curr.thresholds_pat[ind_thres_ruleout]
      pred_thres_ruleout=pred<threshold_ruleout
      ruleout_pos=np.sum(pred_thres_ruleout[index_true])
      ruleout_neg=np.sum(pred_thres_ruleout[index_false])

      ind_thres_rulein=np.searchsorted(metrics_curr.case_FPR,(1-specificity_rulein),side='right')
      threshold_rulein=metrics_curr.thresholds_pat[ind_thres_rulein]
      #print('Threshold {:.4f}'.format(threshold_rulein))
      pred_thres_rulein=pred>threshold_rulein
      rulein_pos=np.sum(pred_thres_rulein[index_true])
      rulein_neg=np.sum(pred_thres_rulein[index_false])

      left_pos=np.sum(~(pred_thres_rulein | pred_thres_ruleout)[index_true])
      left_neg=np.sum(~(pred_thres_rulein | pred_thres_ruleout)[index_false])

      sub=fig.add_subplot(gs[i_m,0])
      if i_m==0:
        title_str='{}\nSensitivity Rule-out: {:.2f}\nSpecificity Rule-in: {:.2f}'.format(
          'Simulation',sensitivity_ruleout,specificity_rulein)
        sub.set_title(title_str,pad=20,fontsize=10)

      if 1==1:
        sub.text(
          0.05,1-i_m*.3-.2,
          "{}".format(name_dict[nn_model.lower()]),
          transform=fig.transFigure,
          fontsize=10,
          ha="right",
          va="center",
          rotation=90
          )

      #
      # Flow matrix:
      #
      # rows    = source categories (left bar)
      # columns = destination categories (right bar)
      #
      # Example:
      #   flows[0, 1] = 15
      #
      # means that 15 units flow from left category A
      # into right category B.
      # ---------------------------------------------------------------------
      flows = np.array([
          [ruleout_neg, left_neg, rulein_neg],   # neg -> rule in , examine, rule out
          [ruleout_pos, left_pos, rulein_pos  ],   # pos -> rule in , examine, rule out

      ])

      # ---------------------------------------------------------------------
      # Figure setup
      # ---------------------------------------------------------------------

      x0 = 0          # x-position of left stacked bar
      x1 = 4          # x-position of right stacked bar
      bar_w = 0.7

      # Total size of each category on both sides
      left_totals = flows.sum(axis=1)
      right_totals = flows.sum(axis=0)

      # Bottom coordinates of stacked segments
      left_base = np.r_[0, np.cumsum(left_totals)[:-1]]
      right_base = np.r_[0, np.cumsum(right_totals)[:-1]]

      # ---------------------------------------------------------------------
      # Draw left stacked bar
      # ---------------------------------------------------------------------
      for i, value in enumerate(left_totals):
          sub.bar(
              x0,
              value,
              width=bar_w,
              bottom=left_base[i],
              color=colors_left[i],
              zorder=3,
          )

          sub.text(
              x0 - 0.55,
              left_base[i] + value / 2,
              left_labels[i],
              ha="right",
              va="center",
          )
          if i==1:
            ref_per=all_pos/N_cases*100
          else:
            ref_per=all_neg/N_cases*100
          sub.text(
              x0,
              left_base[i] + value / 2,
              '{:.1f}\\%'.format(ref_per),
              ha="center",
              va="center",
              fontsize=6,
          )


      # ---------------------------------------------------------------------
      # Draw right stacked bar
      # ---------------------------------------------------------------------
      for j, value in enumerate(right_totals):
          sub.bar(
              x1,
              value,
              width=bar_w,
              bottom=right_base[j],
              color=colors_right[j],
              zorder=3,
          )

          sub.text(
              x1 + 0.55,
              right_base[j] + value / 2,
              right_labels[j],
              ha="left",
              va="center",
          )

          sub.text(
              x1 ,
              right_base[j] + value / 2,
              '{:.1f}\\%'.format(right_totals[j]/N_cases*100),
              ha="center",
              va="center",
              fontsize=6,
              zorder=10,
          )


      # ---------------------------------------------------------------------
      # Running offsets track where the next flow starts within
      # each stacked category.
      #
      # Example:
      #   If A has already sent 10 units somewhere,
      #   the next flow from A starts immediately above those 10 units.
      # ---------------------------------------------------------------------
      left_offsets = left_base.copy()
      right_offsets = right_base.copy()

      # ---------------------------------------------------------------------
      # Draw one curved band for every non-zero flow.
      # ---------------------------------------------------------------------
      for i in range(flows.shape[0]):
          for j in range(flows.shape[1]):

              value = flows[i, j]

              if value == 0:
                  continue

              # Vertical extent on left side
              y0_bottom = left_offsets[i]
              y0_top = y0_bottom + value

              # Vertical extent on right side
              y1_bottom = right_offsets[j]
              y1_top = y1_bottom + value

              curved_band(
                  ax=sub,
                  x0=x0 + bar_w / 2,
                  x1=x1 - bar_w / 2,
                  y0_bottom=y0_bottom,
                  y0_top=y0_top,
                  y1_bottom=y1_bottom,
                  y1_top=y1_top,
                  color=colors_left[i],
                  alpha=0.35,
                  curvature=0.35,
              )

              # Advance offsets so the next flow starts above this one
              left_offsets[i] += value
              right_offsets[j] += value

    # ---------------------------------------------------------------------
    # Cosmetic formatting
    # ---------------------------------------------------------------------
      sub.set_xlim(-1.2, 5.2)
      sub.set_ylim(0, flows.sum())

      sub.set_xticks([x0, x1])
      sub.set_xticklabels(["Reference", "Category"])

      sub.set_ylabel("Number of cases")
      #sub.set_title("{}".format(name_dict[nn_model.lower()]))


      sub.spines["top"].set_visible(False)
      sub.spines["right"].set_visible(False)
      sub.spines["left"].set_visible(False)
      sub.axes.get_yaxis().set_visible(False)
      if i_m!=2:
        sub.spines["bottom"].set_visible(False)
        sub.axes.get_xaxis().set_visible(False)

      
    #fig.show()
    fig.savefig('Plot/ruleinruleout_{}.pdf'.format(case_curr))
    fig.savefig('Plot/ruleinruleout_{}.svg'.format(case_curr))
    fig.savefig('Plot/ruleinruleout_{}.eps'.format(case_curr),dpi=1200)




# <codecell>
"""
Overview figure
Fig.3
"""


import matplotlib.patches as patches
from matplotlib.colors import ListedColormap, BoundaryNorm

case_dict={}

case_dict['case_100']={
  'sensitivity_ruleout': 1.0,
  'specificity_rulein': 1.0,
}

case_dict['case_spec98']={
  'sensitivity_ruleout': 1.0,
  'specificity_rulein': 0.98,
}

case_list=[
  'case_100',
  'case_spec98'
]


nn_list=['zssmnet','itunet','rsnnunet']
#nn_list=nn_list[:1]
case_name_dict={
  'case1': 'Simulation',
  'case2': 'Simulation',
}


if 1==2:
  for case_name in case_list:
    sensitivity_ruleout= case_dict[case_name]['sensitivity_ruleout']
    specificity_rulein = case_dict[case_name]['specificity_rulein']
    
    # ==========================================================
    # data
    # ==========================================================
    # Binary columns
    list_resAI=[]
    fig_title='{}:\n Sensitivity Rule-out: {:.2f}\ Specificity Rule-in: {:.2f}'.format(
      'Simulation Overview',sensitivity_ruleout,specificity_rulein)

    for i_m,nn_model in enumerate(nn_list):
      print(nn_model)
      print('---------------')
      metrics_curr=metrics_dict[nn_model]
      resAI=np.array(list(metrics_curr.case_pred.values()))
      #find threshold for AI score to match sensitivity
      ind_thres_rulein=np.searchsorted(metrics_curr.case_FPR,(1-specificity_rulein),side='right')
      threshold_rulein=metrics_curr.thresholds_pat[ind_thres_rulein]
      resAI_rulein=np.array(resAI>threshold_rulein,dtype=float)
      
      ind_thres_ruleout=np.searchsorted(metrics_curr.case_TPR,sensitivity_ruleout,side='left')
      threshold_ruleout=metrics_curr.thresholds_pat[ind_thres_ruleout]
      resAI_ruleout=np.array(resAI<threshold_ruleout,dtype=float)*(-1)

      #rule in: 1 rule out:-1 examine: 0 
      list_resAI.append(resAI_rulein+resAI_ruleout)

    pat_name = np.array([i for i in pat_info_dict])
    REF = np.array([pat_info_dict[i][0] for i in pat_info_dict],dtype=float)
    RD = np.array([pat_info_dict[i][1] for i in pat_info_dict],dtype=float)

    sort_arr = np.array(list(zip(REF,RD)),
                        dtype=[('REF', float), ('RD', float)])
    sort_case=np.argsort(sort_arr,kind='stable',order=['REF','RD'])

    #sort_case=np.argsort(REF)
    REF=REF[sort_case].reshape(-1,1)
    RD=RD[sort_case].reshape(-1,1)

    resAI=np.array(list_resAI,dtype=float)[:,sort_case].T

    num_main_col=len(REF)//100+1
    pad_leng=num_main_col*100-len(REF)
    #needed to fill space
    REF=np.ma.masked_invalid(np.pad(REF,((0,pad_leng),(0,0)),constant_values=np.nan))
    RD=np.ma.masked_invalid(np.pad(RD,((0,pad_leng),(0,0)),constant_values=np.nan))
    resAI=np.ma.masked_invalid(np.pad(resAI,((0,pad_leng),(0,0)),constant_values=np.nan))

    pat_sort=pat_name[sort_case]
    pat_exam_nr_simple=np.arange(1,len(pat_sort)+1)


    # ==========================================================
    # Colormap
    # ==========================================================
    color_list = [
        "#0b6b37",   # green
        "#fee08b",   # yellow
        "#f46d43",   # orange
        "#b2182b"    # red
    ]

    color_arr=np.array(color_list)

    cmap = ListedColormap(color_list)
    cmap.set_bad("white")

    norm = BoundaryNorm([1.5,2.5,3.5,4.5,5.5], cmap.N)

    cmap_ai = ListedColormap(color_arr[[0,2,3]])
    norm_ai = BoundaryNorm([-1.5,-.5,0.5,1.5], cmap_ai.N)
    cmap_ai.set_bad("white")


    # ==========================================================
    # Figure
    # ==========================================================
    figsize=mrm.fig_size(1.,ratio=1.4,format='portrait')
    fig = P.figure(figsize=figsize)
    fig.suptitle(fig_title)

    gs_main = fig.add_gridspec(
      2,
      num_main_col,
      height_ratios=[0.05,0.95],
      hspace=0.03,
      wspace=0.3,
      left=.05,right=.99,
      bottom=.07,top=.92,
    )

    ax_leg = fig.add_subplot(gs_main[0,:])

    ax1_list=[]

    for i in range(num_main_col):

      gs = gridspec.GridSpecFromSubplotSpec(1,3,
        width_ratios=[1,1,len(nn_list)],
        subplot_spec=gs_main[1,i],
      )

      ax1 = fig.add_subplot(gs[0,0])
      ax2 = fig.add_subplot(gs[0,1])
      ax3 = fig.add_subplot(gs[0,2])
      ax1.invert_yaxis()
      ax2.invert_yaxis()
      ax3.invert_yaxis()
      ax1_list.append(ax1)
      # ==========================================================
      # Heatmaps
      # ==========================================================
      ax1.pcolormesh(
          REF[i*100:(i+1)*100],
          cmap=cmap,
          #norm=norm,
          edgecolors='white',
          linewidth=.6
      )

      ax2.pcolormesh(
          RD[i*100:(i+1)*100],
          cmap=cmap,
          #vmin=2.,
          norm=norm,
          edgecolors='white',
          linewidth=.6
      )
      ax3.pcolormesh(
        resAI[i*100:(i+1)*100],
        cmap=cmap_ai,
        norm=norm_ai,
        edgecolors='white',
        linewidth=.6
      )
      #fig.show()
      # ==========================================================
      # Formatting
      # ==========================================================
      if 1==1:
        ax1.set_xticks([.5])
        ax1.set_xticklabels(['Reference'], rotation=90)
        ticklabel=ax1.get_xticklabels()[0]
        ax2.set_xticks([.5])
        ax2.set_xticklabels(['Primary'], rotation=90)
        ax3.set_xticks(np.arange(0,len(nn_list))+.5)
        ax3.set_xticklabels(['{}'.format(name_dict[i]) for i in nn_list], rotation=90)

        if i==num_main_col-1:
          ax1.tick_params(axis='x', which='major', pad=-176)
          ax2.tick_params(axis='x', which='major', pad=-176)
          ax3.tick_params(axis='x', which='major', pad=-176)

        ax1.text(
          -.5,0,
          "Case Number",
          transform=ticklabel.get_transform(),
          ha=ticklabel.get_ha(),
          va=ticklabel.get_va(),
          rotation=ticklabel.get_rotation(),
          fontsize=ticklabel.get_fontsize(),
          clip_on=False,
        )


        for ax_curr in [ax1,ax2,ax3]:
          ax_curr.set_yticks([])
          for s in ax_curr.spines.values():
              s.set_visible(False)
          ax_curr.xaxis.set_tick_params(color='none')
        if 1==1:
          yticklabels=pat_sort[i*100:(i+1)*100]
          ax1.set_yticks(np.arange(len(yticklabels))+.5)
          ax1.set_yticklabels(yticklabels)
          ax1.yaxis.set_tick_params(color='none')


    # ==========================================================
    # Legend axis
    # ==========================================================
    if 1==1:
      ax_leg.axis('off')
      ax_leg.set_xlim(0,1)
      ax_leg.set_ylim(0,1)
      dxs = 0.065
      dxm = 0.1
      dxb=0.15

      colors_rec=[color_list[0],color_list[-1]]+color_list+[color_list[0],color_list[2],color_list[3]]

      labels = ['No csPCa','csPCa',"$\\leq2$","3","4","5",'Rule-out','Radiologist\nAssessment','Rule-in']
      dx_list= [0,dxm,dxb,dxs,dxs,dxs,dxb,dxm,dxm]
      title_list=['Reference','','','Primary MRI Assessment','','','','AI','']
      start = (1-(np.sum(dx_list)))/2
      x_list=start+np.cumsum(dx_list)
      wdr=.05
      x=start
      for i,(c,lab) in enumerate(zip(colors_rec,labels)):
        x = x_list[i]
        ax_leg.add_patch(
            patches.Rectangle(
                (x-wdr/2,0.55),
                wdr,
                0.18,
                facecolor=c
            )
        )

        ax_leg.text(
            x,
            0.42,
            lab,
            ha='center',
            va='top',
            fontsize=10
        )
        if title_list[i]:
          if i<6:
            pos_txt=(x+x_list[i+1])/2
          else:
            pos_txt=x
          ax_leg.text(pos_txt,.92,title_list[i],
                      ha='center',
                      fontsize=13,
                      fontweight='bold')

    name_plot='ruleinruleout_overview_{}'.format(case_name)
    #fig.show()
    fig.savefig('Plot/{}_withIDs.pdf'.format(name_plot))
    for i_ax,pl_ax in enumerate(ax1_list):
      yticklabels=pat_exam_nr_simple[i_ax*100:(i_ax+1)*100]
      pl_ax.set_yticklabels(yticklabels)
    fig.savefig('Plot/{}.pdf'.format(name_plot))
    fig.savefig('Plot/{}.svg'.format(name_plot))

# <codecell>
