from branch_stats import report,Path
labels=['angle','time','roots','neutral','unpooled','strong','fine','coarse']
if __name__=='__main__':report(Path('angle'),labels,['time','roots','neutral','fine'])
